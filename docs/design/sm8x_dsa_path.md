# SM8x DSA path for ERNIE 5.5 flash — Jetson Orin cluster

Status: approved 2026-12-08 (base pinned; plan in docs/superpowers/plans/2026-12-08-ernie-sm8x-dsa.md — local-only, untracked in this repo)
Scope: `vllm-backport` (fork, tag **v0.14.4**) + `vLLM-ERNIE` (plugin)

## 0. Base & environment decision (2026-12-08)

- **Target base: fork tag v0.14.4** (latest). Chosen over v0.13.1 because the
  design's sink-capable DSA templates (`hy_v4/ampere/sparse_mla.py`,
  `rocm_sparse_attn_fp8_ds_mla`, `indexer_topk.py`) exist only from v0.14.x
  onward (absent at v0.13.1); v0.13.1 has only the HCA-side template
  (`deepseek_v4/ampere`). DS4 is user-verified on v0.13.1 and v0.14.3.
- **v0.14.3 → v0.14.4 delta is trivial** for this design: `vllm/v1/attention/
  selector.py` adds `_use_spec_decode` to the backend-selection cache key
  (+5 lines) plus docker bumps. Relevant because ERNIE runs DSpark (spec
  decode on), so the 0.14.4 selector fix is beneficial — but the fork's
  SM8x route is chosen by model glue, not the platform selector.
- **Dev/test image: `mitakad/vllm:0.14.3.wtdcode.vllm-backport-r39.2.\
  tegra-aarch64-cp312-cu132-24.04`** (already built, pushed, DS4-proven). All
  code in this design is pure Python + Triton (JIT at runtime), so the new
  `deepseek_v32/ampere/` module and plugin shims can be overlaid onto the
  existing image's site-packages (no image rebuild) for fast iteration.
- **Final image: v0.14.4** rebuilt from fork source with the new module, the
  ERNIE plugin installed, for the cluster deployment.
- The current Pi/LLM session host runs the v0.13.1 image.
- Default frontend is Python; Rust frontend is optional (off by default).

## 1. The problem

`ernie-x4.sh` (ERNIE-5.5-Flash-Preview on the 4-node Jetson Orin cluster,
TP=4, SM 8.7) crashes at model load:

```text
vllm_ernie/models/ernie5_5/nvidia/attention.py
  _check_sink_backend()
    ERNIE 5.5 DSA needs the sink-capable FLASHMLA_SPARSE backend:
    compute capability not supported
```

`Ernie5_5FlashMLASparseImpl` (`FlashMLASparseImpl` + attn sinks) is only
validated for `capability.major in [9, 10]` (`FlashMLASparseBackend
.supports_compute_capability`). SM8x (Ampere/Ada, incl. Jetson Orin 8.7) is
dropped by every sink-capable sparse-MLA backend in the plugin, so nothing
can serve the 6 DSA layers (of 43) — which are the only layers with full
context access (top-2048 sparse MLA with attention sinks).

DeepSeek V4 Flash *already* works on SM8x (the `ds4-x4.sh` profile runs it
there today) via the fork's `vllm/models/deepseek_v4/ampere/` route. The ERNIE
plugin was not given the same treatment. This design covers both sides of
that gap.

## 2. What already exists (templates)

| Piece | Where | Shape |
| --- | --- | --- |
| DSV4 SM8x route | `vllm/models/deepseek_v4/ampere/ampere_sparse.py` | `DeepseekV4AmpereMLAAttention` (ROCm Triton path on CUDA Ampere) + `TRITON_MLA_SPARSE_DSV4`; 256-token pages; bf16/auto + fp8_ds_mla; no sinks; selected by `_select_dsv4_attn_cls()` in `nvidia/model.py`; rejected for non-SM8x backends. |
| hy_v4 SM8x sink-capable route | `vllm/models/hy_v4/ampere/sparse_mla.py` | **`HYV4AmpereMLASparseBackend`** — ROCm Triton path *with `attn_sink`*, 64-token pages (ragged), plain Triton/`torch` (no `aiter`). `supports_compute_capability == major==8`. This is the closest template for ERNIE DSA. |
| hy_v4_flash SM8x route | `vllm/models/hy_v4_flash/ampere/` | `capability_majors = (8,)` pattern + `FlashAmpereSparseBackend`/`FlashAmpereSWABackend` + Triton-scored indexer (`fp8_paged_mqa_logits_triton`). Most recent template. |
| Generic TRITON_MLA_SPARSE | `vllm/v1/attention/backends/mla/triton_mla_sparse.py` | XPU-derived; head sizes 512/576; no sinks; used to win SM8x auto-selection for `deepseek_v32` today. |
| Triton indexer fallback | `vllm/model_executor/layers/sparse_attn_indexer.py` | `fp8_mqa_logits_triton` / `fp8_paged_mqa_logits_triton` when DeepGEMM is unsupported (SM8x); top-k via `per_row` (`top_k_per_row_prefill`). |
| Indexer top-k | `vllm/model_executor/layers/indexer_topk.py` | `cooperative`/`persistent`/`deep_select` are SM100-only; SM8x lands on `per_row`. |
| Triton KV-cache helpers | `vllm/v1/attention/ops/fp8_sm80.py` | e4m3fn LUT for sub-SM89 encode/decode. |

**What does not exist yet:** any SM8x route with sinks for the V3.2/DSA family.
`deepseek_v32` (DeepSeek V3.2 / GLM-5.2 / ERNIE-style DSA) has no `ampere/`
sibling. The plugin only has SM90+ classes.

## 3. Design

### 3.1 Fork (`vllm-backport`) — `vllm/models/deepseek_v32/ampere/`

New module, mirroring `hy_v4/ampere/` + `deepseek_v4/ampere/`:

```text
vllm/models/deepseek_v32/ampere/
  __init__.py          # SPDX-only; consumers import from ...ampere.sparse_mla
  sparse_mla.py         # the backend + impl + metadata builder
```

- **`DeepseekV32AmpereMLASparseMetadata`** — `SparseMLACommonMetadata` +
  `paged_kv_indices`/`paged_kv_indptr` (ragged row packing like hy_v4's).
- **`DeepseekV32AmpereMLASparseMetadataBuilder`** —
  `SparseMLACommonMetadataBuilder`; `_cudagraph_support = UNIFORM_BATCH`;
  allocate `paged_kv_indices`/`paged_kv_indptr` workspace
  (`max_num_batched_tokens * topk_tokens` and `max_num_batched_tokens + 1`).
- **`DeepseekV32AmpereMLASparseImpl(ROCMAiterMLASparseImpl)`** — reuses the
  ROCm Triton sparse-MLA kernels (plain Triton, no `aiter`), which already
  take `attn_sink`. Query arrives as the absorbed MQA query `[T, heads, 576]`
  (512 latent + 64 rope), same as hy_v4 — so `head_size = kv_lora_rank +
  qk_rope_head_dim` validates cleanly and `nope_head_dim=kv_lora_rank` /
  `rope_head_dim=576-512` checks out. Sinks: float32, `[num_heads]`,
  contiguous (base-impl `sinks` kwarg, unchanged).
    - bf16/`auto` cache: `rocm_sparse_attn_prefill(ragged_indices, ragged_indptr)` + sinks (single-pass, both prefill & decode).
    - `fp8_ds_mla` cache: `rocm_sparse_attn_fp8_ds_mla` (single-pass, reads the
    656-byte DeepSeek V4-style record; `head_dim == 576`, `output == (T, heads, 512)`)
    with sinks. This is the same kernel hy_v4 uses and the same layout DSV4
    uses on SM8x — required for the cluster's 9 GB KV profiles. **Note: the
    fp8_ds_mla Triton reader hardcodes output width 512 = `kv_lora_rank`;
    do NOT use this path for a model whose v_head_dim differs from the
    output width — for ERNIE this is fine (v_head_dim=256 is projected from
    the 512-wide latent by `_v_up_proj` downstream, exactly like hy_v4).**
    - `topk_indices_buffer` layout: ragged top-k (pack first-`indptr` entries,
    `triton_convert_req_index_to_global_index`), so any indexer row layout works.
    - No context-parallelism (matches hy_v4/DSV4 SM8x: raise `NotImplementedError`).
    - `record_logical_topk_ready` is inherited (shared top-k buffer).
- **`DeepseekV32AmpereMLASparseBackend(ROCMAiterMLASparseBackend)`** —
    - `is_sparse = True`, `supports_compute_capability(cap): major == 8`,
    - `supports_sink() == True` (mirrors `HYV4AmpereMLASparseBackend`),
    - `get_supported_kernel_block_sizes() -> [MultipleOf(64)]` (DSA indexer
    backend shares the KV group and requires 64-token pages),
    - `get_supported_head_sizes() -> [512, 576]` (V3.2-class dims),
    - `get_builder_cls/impl_cls/metadata_cls` — the ampere classes,
    - `supported_kv_cache_dtypes = ["auto", "bfloat16", "fp8_ds_mla", "nvfp4_ds_mla"]`
    (`nvfp4_ds_mla` is opt-in: `VLLM_PREFER_NVFP4_DS_MLA_KV=1` makes MLAAttention
    serve 352-byte nvfp4_ds_mla records on backends declaring
    `serves_nvfp4_ds_mla`; the engine-wide dtype stays fp8_ds_mla) (and `"fp8"`/`"fp8_e4m3"`
    as the base class already funnels into fp8_ds_mla-style reads? — for the
    plugin we only need auto+bf16+fp8_ds_mla; keep parity with hy_v4),
    - `supports_pcp() == False`, `supports_dcp() == False`,
    - Keep the inherited name (`ROCM_AITER_MLA_SPARSE`-style) the same way
    hy_v4 does — shared MLA code keys row-addressed KV views / JIT warmups
    off the name.
- **Glue**: `vllm/models/deepseek_v32/nvidia/model.py` gains
  `_select_dsv32_attn_cls(vllm_config)` mirroring DSV4's `_select_dsv4_attn_cls`:
    - `capability.major == 8`: reject any explicit `--attention-backend`
    (all non-`None` backends) with a clear error; return the ampere
    class (a `DeepseekV32Attention` subclass with `backend_cls = …Ampere…`).
    - else: keep the current `attn_backend=None` path (auto-selection, FlashMLA
    on SM90+).

  Additionally register the new backend name in
  `vllm/platforms/cuda.py`'s SM88 branch only if auto-selection needs it —
  prefer the model-glue rejection so the choice stays explicit and loud.

  Add `sparse_mla.py`'s impl `forward_mha`? — No: ERNIE/hy_v4 rely on
  `sparse_mla_force_mqa` (top-k MQA for all rows), so only `forward_mqa`.

**Non-goal**: touching the generic `TRITON_MLA_SPARSE` / `triton_mla_sparse.py`
backend — it stays untouched (head sizes 512/576, no sinks). The new ampere
backend exists beside it and is only selected on SM8x by glue.

### 3.2 Plugin (`vLLM-ERNIE`) — `ernie5_5/nvidia/`

`attention.py`:

- `select_ernie5_5_hca_cls(vllm_config) -> type[DeepseekV4Attention]`
  (was `select_ernie5_5_hca_cls(kv_cache_dtype)`):
    - `capability.major == 8` → `Ernie5_5HCAAmpereMLAAttention` (new, one-line
    class: `Ernie5_5HCAAttentionMixin + DeepseekV4AmpereMLAAttention`).
    `_select_dsv4_attn_cls`-style rejection of explicit non-TRITON_MLA_SPARSE_DSV4 backends
    applies through the DSV4 model glue unchanged (`select_ernie5_5_hca_cls` is called with the
    class directly, so no glue change is needed here — the ampere class already enforces itself).
    - SM90+: keep the dtype split (`fp8*` → FlashMLA, else FlashInfer).
- `Ernie5_5DSAAttention.__init__` (DSA layers):
    - `_check_sink_backend(head_size, kv_cache_dtype)` — replace the FLASHMLA_SPARSE-only
    raise with: on SM8x, `Ernie5_5AmpereMLASparseBackend.validate_configuration(...)`;
    on SM90+, keep FLASHMLA_SPARSE as-is (same fail-closed message style).
    - Construct `self.mla_attn` with `attn_backend=` the SM8x-sink-capable backend on
    SM8x (mirroring how the plugin currently constructs the FlashMLA backend for SM90+),
    else the current `Ernie5_5FlashMLASparseBackend`. Keep the `sinks=self.attn_sink`
    kwarg — the base MLAAttention forwards it to the impl unchanged.
    - Keep `get_current_vllm_config().attention_config.sparse_mla_force_mqa = True`
    (top-k MQA path for prefill too) — unchanged.
- New class in `attention.py` or a small new module `ampere_mla.py`:
    - `Ernie5_5AmpereSparseBackend(DeepseekV32AmpereMLASparseBackend)` — the plugin's
    named backend (mirrors `Ernie5_5FlashMLASparseBackend`'s role): `get_name()` kept
    (shared code keys the 64-token-page DSA layout / indexer specs off the name),
    `get_metadata_cls/impl_cls/builder_cls`, `supported_compute_capability = (8,)`.
    - `_dsa_kernel_block_sizes` stays the shared helper (already used); the ampere backend
    uses the same 64-token DSA pages (`_dsa_page_spec` is page-spec-level, not backend
    level).
- `Ernie5_5MLAAttention` — unchanged (just 64-token DSA pages via `_dsa_page_spec`).
- `model.py` — `select_ernie5_5_hca_cls` call site passes `vllm_config` now.
- **Guard rails**:
    - `select_ernie5_5_hca_cls` and the DSA backend both reject a non-SM8x GPU
    explicit `--attention-backend` with a clear message (DSV4 does the same).
    - FlashIndexer (`attach_flashindexer_gate`) — reject on SM8x with a clear error
    (`--hf-overrides '{"enable_flashindexer": true}'` is an SM90+/DeepGEMM feature; its
    gate path is unverified against the Triton logits path). The default
    (`enable_flashindexer=False`) is unchanged.
    - Indexer: `indexer_kv_dtype="mxfp4"` stays rejected on SM8x (already raises in
    `dsa_indexer_uses_fp4` — keep as-is; the recipe must not pass it).
    - `Ernie5_5Indexer.setup_fused_topk` — no change: the HALOps fused top-k defaults
    to off (`VLLM_ERNIE_HALOPS_INDEXER_TOPK` default 0) and is absent on SM8x.
    - FP4 indexer cache stays off; FP8 indexer cache uses the Triton fallback.
- `select_ernie5_5_hca_cls` + DSA selection are used by both target model and
  the DSpark draft (`Ernie5_5DSparkModel` reuses `Ernie5_5DecoderLayer`) — the
  draft inherits the same class selection automatically.

### 3.3 Cluster image / deployment

- The sm8x routes are fork-only (`hy_v4_flash/ampere`, `deepseek_v4/ampere`);
  they are **not** in official vLLM 0.32.0. The Jetson image must be
  rebuilt from the fork (`wtdcode/vllm-backport`) after the fork lands.
- `vllm-profiles/ernie-x4.sh` (new profile based on the DSV4 style):
  `--kv-cache-dtype fp8_ds_mla` (HCA + DSA layers both support it),
  `--block-size 256`? — **No**: DSA pages are 64-token and packed beside the
  256-token HCA pages; keep the existing DSV4 conventions (256-token block
  size is a user flag in `ds4-x4.sh`, but the plugin's `_dsa_page_spec` pins
  DSA pages at 64 and the block size at the page level; the profile should
  keep the DSV4-style fp8_ds_mla + block-size 256 if the plugin's cache
  spec stays valid — verify `page_size` compatibility at implementation time).
    - `--enable-expert-parallel`, `--disable-custom-all-reduce`,
    - `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE",...}'`
    (same shape as `ds4-x4.sh`).
- Do not pass `--attention-backend` (let the model glue choose; explicit
  refusal for anything else).
- Do **not** pass `--attention-config '{"indexer_kv_dtype":"mxfp4"}'`.
- Keep `--speculative-config` (DSpark) — validated in `dspark.py`, not per-arch.

## 4. Dispatch / feature-flag matrix (SM8x, ERNIE 5.5-Flash-Preview)

| Component | SM8x path | Notes |
| --- | --- | --- |
| HCA layers (37) | `DeepseekV4AmpereMLAAttention` (fork) via plugin mixin | Shared multi-stream projections; bf16/auto + fp8_ds_mla. |
| DSA layers (6) | new `DeepseekV32AmpereMLASparseBackend` (fork) — ROCm Triton sparse MLA, sinks | bf16/auto + fp8_ds_mla (`rocm_sparse_attn_fp8_ds_mla`). |
| KV cache | `fp8_ds_mla` (656-byte records) for both HCA + DSA; `auto`/bf16 fallback | 256-token blocks; 64-token DSA pages packed via `_dsa_page_spec` (`block_stride_alignment = lcm(512, hca_row, dsa_row)`). Opt-in `VLLM_PREFER_NVFP4_DS_MLA_KV=1`: DSA layers serve 352-byte `nvfp4_ds_mla` records on backends declaring `serves_nvfp4_ds_mla`; engine-wide dtype stays fp8_ds_mla. |
| Indexer | fixed: FP8 indexer cache, Triton MQA logits (`fp8_mqa_logits_triton`), `per_row` top-k | No DeepGEMM; no `get_paged_mqa_logits_metadata` (not DeepGEMM); DeepGEMM helper calls are gated on `has_deep_gemm()` (builder) / `dsa_indexer_uses_fp4()` (constructor). |
| `indexer_kv_dtype` | `fp8` only | `mxfp4` rejected (raises). |
| FlashIndexer | rejected with clear error | SM90+/DeepGEMM feature. |
| HALOps fused top-k | off by default, absent | Env-var off; no `halops` import. |
| o_proj / VHA+RoPE fuses | `GatedDeepGemmLinear.wrap` → None (no DeepGEMM) → plain `wo_b`; `_fuse_vha_quant` requires FP8 wo_a → False → shared Triton path | bf16/auto caches: plain `torch.bmm` + `rope_quant` Triton kernels. FP8 wo_a + Triton fuse: only if the Triton path is wired for it (out of scope — keep bf16 o_proj path). |
| MoE / mHC | mostly unchanged | Standard vLLM machinery; `maybe_execute_in_parallel` works on SM8x. The mHC fused post+pre SM8x tilelang kernel disable (all sub-SM90 CUDA parts; SM87 IMA/launch-timeout) was split out to a separate branch/PR — this branch keeps the fused path enabled, so it must not be deployed on SM87 before that PR lands. |
| DSpark | unchanged | Draft reuses `Ernie5_5DecoderLayer` → same class selection. |
| ECHO / MTP | unchanged | Same layer selection path. |

## 5. Out of scope / rejected on SM8x

- MXFP4 indexer cache (Blackwell-only).
- FlashIndexer head-router (DeepGEMM/HALOps-era).
- HALOps fused MQA-logits+top-k (measured on SM100).
- `--kv-cache-dtype mxfp4_mla` for the MLA layers (same as DSV4's SM8x docs).
- Context parallelism (PCP/DCP) for the DSA layers — raise, as the DSV4
  Ampere route does.
- `fp8_ds_mla` **in the indexer**? — the indexer cache is an FP8 e4m3 + scale
  layout, independent of the sparse-MLA KV cache layout — it stays FP8.

## 6. What will raise vs what runs

| Call | SM8x |
| --- | --- |
| `_check_sink_backend` (SM90+) | `FLASHMLA_SPARSE` raise if unsupported — unchanged |
| `_check_sink_backend` (SM8x) | validated against the ampere backend — raise on unsupported dtype/page/heads |
| `dsa_indexer_uses_fp4(...)` with `mxfp4` | `ValueError` — unchanged |
| `attach_flashindexer_gate(...)` | `ValueError` (new) |
| Explicit `--attention-backend` on SM8x | reject with a clear message (new for DSA; DSV4 already does for the DSV4 class) |

## 7. Verification plan

1. Unit/import-level: `deepseek_v32/ampere` classes import and instantiate a
   scratch layer on an SM8x-shaped dummy config (head_size 576, sinks, 64-token
   pages, ragged top-k) — run with `pytest tests/models/test_deepseek_v32.py`
   (or a new `test_deepseek_v32_ampere.py` if none fits) — new tests follow
   the design rule: smallest setup that reproduces the failure.
2. Fork unit tests: `tests/models/deepseek_v4`-style Ampere parity tests for the
   DSA route (identical to the hy_v4/dsv4 ampere patterns).
3. Plugin end-to-end: bring `ernie-x4.sh` (DSV4-style profile) up on the live
   cluster — load + a 128K generation — then on `ernie-x4.sh`-equivalent with
   FP4/FP8 weights.
4. Baseline vs SM90+: same requests, decode/TPOT/prefill parity check.

Manual on-hardware runs (not in CPU/GPU CI lanes):

- SM8x kernel parity (test_ampere_sparse_mla.py, SM8x-gated; skips off CUDA
  or off SM8x):
  `pytest tests/models/deepseek_v32/test_ampere_sparse_mla.py -v` on an SM8x
  device (e.g. Jetson Orin). CPU contract tests
  (`test_deepseek_v32_ampere.py`) run in the CPU lane instead.

## 8. Risks / open questions

1. **fp8_ds_mla + sinks in the DSA layers**: the `rocm_sparse_attn_fp8_ds_mla`
   kernel asserts `output == [T, heads, 512]` (the `kv_lora_rank` width), which
   matches ERNIE's 512-wide latent (v_head_dim is projected separately). Worth a
   numerical parity test against the bf16 reference before trusting the
   9 GB KV profile on the cluster.
2. **Fused Triton sparse-MLA query-concat workspace**: `q_concat_buffer` is
   allocated as `[max_num_batched_tokens, num_heads, head_size]` — head_size=576,
   ~1.2 GB for 128K --max-num-batched-tokens × 4 heads × TP4 — confirm peak
   memory on the Jetson (≈18 GB VRAM/node) with the actual ERNIE shapes.
3. **CuDNN-free fp8_ds_mla writers**: `DeepseekV4AmpereMLAAttention` (used by
   this route via its inheritance to the plugin's HCA class) writes the DSV4
   record bytes — that path is proven on the cluster for DSV4; the DSA layer's
   record layout (64-token pages + `_dsa_page_spec` stride alignment) is the
   new piece and must be verified against the live indexer path, not just the
   single-pass kernel.
4. **ECHO/MTP and DSpark**: apply the same class selection — drafts must not be
   built with the sm90 classes. (`Ernie5_5DSparkModel` shares `Ernie5_5DecoderLayer`.)
5. **Parity with DSV4**: the DSA layer reuses hy_v4's impl *class pattern*, not
   `DeepseekV4`'s impl — the two routes are intentionally separate classes, but
   must stay numerically equivalent (no skipping of the MLAAttention
   absorption, RoPE wiring, or sink folding).
