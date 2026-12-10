# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V3.2-family SM8x sparse MLA: logical top-k rows with holes, read
through a paged BF16, fp8_ds_mla, or nvfp4_ds_mla cache, match sink-softmax
attention over each row's live keys."""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform

capability = current_platform.get_device_capability()
if not current_platform.is_cuda() or capability is None or capability.major != 8:
    pytest.skip("DeepSeek V3.2 SM8x sparse MLA", allow_module_level=True)

from vllm.models.deepseek_v32.ampere.sparse_mla import (  # noqa: E402
    DeepseekV32AmpereMLASparseImpl,
    DeepseekV32AmpereMLASparseMetadata,
)

DEVICE = "cuda"
RANK, DIM, BLOCK, TOPK, SCALE = 512, 576, 64, 2048, 0.07
FP8_ROW_BYTES = 656
NVFP4_ROW_BYTES = 352
# e2m1 magnitudes; a nibble is sign<<3 | index.
_E2M1_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _nvfp4_ds_mla_pool(values):
    """Packs BF16 rows into 352-byte nvfp4_ds_mla records and decodes in torch.

    Mirrors the fused MLA writer's MLA_CACHE_NVFP4 branch: [0,256) packs 512
    e2m1 latents (low nibble = even element, RNE to the e2m1 grid), [256,320)
    is 64 unscaled e4m3 RoPE bytes, [320,352) holds 32 e4m3 per-16-element
    latent scales at byte(s) = 8*(s&3) + (s>>2).

    Returns the `[blocks, slots, 352]` byte pool and the decoded rows the
    reader kernel must reproduce.
    """
    num_blocks, slots, _ = values.shape
    pool = torch.zeros(
        num_blocks, slots, NVFP4_ROW_BYTES, dtype=torch.uint8, device=DEVICE
    )
    flat = values.reshape(-1, DIM).float()
    latent = flat[:, :RANK]
    rope = flat[:, RANK:]
    tiles = latent.unflatten(-1, (RANK // 16, 16))
    amax = tiles.abs().amax(-1, keepdim=True)
    sf8 = torch.clamp(amax / 6.0, min=2.0**-9).to(torch.float8_e4m3fn)
    sf = sf8.float()
    q = (tiles / sf).flatten(-2)
    mag = _E2M1_VALUES.to(DEVICE)
    # Nearest-magnitude index on the e2m1 grid (midpoints between neighbors).
    mids = (mag[1:] + mag[:-1]) / 2
    mag_idx = torch.bucketize(q.abs(), mids)
    neg = q < 0
    nib = neg.to(torch.uint8) << 3 | mag_idx.to(torch.uint8)
    packed = nib[..., ::2] | (nib[..., 1::2] << 4)
    pool[..., : RANK // 2] = packed.reshape(num_blocks, slots, RANK // 2)
    rope8 = rope.to(torch.float8_e4m3fn)
    pool[..., RANK // 2 : RANK // 2 + 64] = rope8.view(torch.uint8).reshape(
        num_blocks, slots, 64
    )
    sf_tile = torch.arange(RANK // 16, device=DEVICE)
    sf_perm = 8 * (sf_tile % 4) + (sf_tile // 4)
    pool[..., RANK // 2 + 64 :][:, :, sf_perm] = sf8.view(torch.uint8).reshape(
        num_blocks, slots, RANK // 16
    )
    # Decode exactly what the reader will see.
    deq = torch.where(neg, -mag[mag_idx], mag[mag_idx])
    deq = deq * sf.expand_as(tiles).flatten(-2)
    stored = torch.cat(
        (
            deq.reshape(num_blocks, slots, RANK),
            rope8.float().reshape(num_blocks, slots, -1),
        ),
        -1,
    )
    return pool, stored


def _fp8_ds_mla_pool(values):
    """Packs BF16 rows with the engine's writer and decodes them in torch.

    Returns the `[blocks, slots, 656]` byte pool and the rows it stores:
    512 e4m3 latents, four fp32 scales (one per 128 latents), 64 BF16 RoPE.
    """
    num_blocks, slots, _ = values.shape
    pool = torch.zeros(
        num_blocks, slots, FP8_ROW_BYTES, dtype=torch.uint8, device=DEVICE
    )
    flat = values.reshape(-1, DIM)
    ops.concat_and_cache_mla(
        flat[:, :RANK].contiguous(),
        flat[:, RANK:].contiguous(),
        pool,
        torch.arange(flat.shape[0], device=DEVICE),
        kv_cache_dtype="fp8_ds_mla",
        scale=torch.ones(1, device=DEVICE),
    )
    latent = pool[..., :RANK].contiguous().view(torch.float8_e4m3fn).float()
    scales = pool[..., RANK : RANK + 16].contiguous().view(torch.float32)
    latent = (latent.unflatten(-1, (4, 128)) * scales[..., None]).flatten(-2)
    rope = pool[..., RANK + 16 :].contiguous().view(torch.bfloat16).float()
    stored = torch.cat((latent, rope), -1)
    # e4m3 keeps three mantissa bits; subnormals step by scale * 2**-9.
    bound = values[..., :RANK].float().abs() / 16
    bound += scales.repeat_interleave(128, -1) * 2**-9
    assert ((latent - values[..., :RANK].float()).abs() <= bound).all()
    assert torch.equal(rope, values[..., RANK:].float())
    return pool, stored


def _reference(q, rows, valid, sinks):
    scores = torch.einsum("thd,tkd->thk", q.float(), rows.float()) * SCALE
    scores.masked_fill_(~valid[:, None], -torch.inf)
    if sinks is not None:
        sink = sinks[None, :, None].expand(q.shape[0], -1, 1)
        scores = torch.cat((scores, sink), -1)
    probs = scores.softmax(-1).nan_to_num(0.0)[..., : rows.shape[1]]
    return torch.einsum("thk,tkd->thd", probs, rows.float()[..., :RANK])


# 120 prefill rows exceed one CTA per SM, where the fp8 read narrows its tile.
@pytest.mark.parametrize("query_len", [1, 40], ids=["decode", "prefill"])
@pytest.mark.parametrize("heads", [4, 8])
@pytest.mark.parametrize("with_sink", [True, False])
@pytest.mark.parametrize("kv_cache_dtype", ["bfloat16", "fp8_ds_mla", "nvfp4_ds_mla"])
def test_forward_mqa_matches_sink_softmax(query_len, heads, with_sink, kv_cache_dtype):
    torch.manual_seed(0)
    num_reqs, seq_len, num_blocks = 3, 3000, 160
    num_tokens = num_reqs * query_len
    # Blocks of other layers sit between this cache's blocks in the pool.
    pool = (torch.randn(num_blocks, 2 * BLOCK, DIM, device=DEVICE) * 0.5).bfloat16()
    # Per-tile fp8 scales differ when the latent tiles do.
    pool[..., :RANK] *= torch.tensor([0.05, 1.0, 2.0, 0.3], device=DEVICE)[
        torch.randint(4, (num_blocks, 2 * BLOCK, 4), device=DEVICE)
    ].repeat_interleave(128, -1)
    stored = pool
    if kv_cache_dtype == "fp8_ds_mla":
        pool, stored = _fp8_ds_mla_pool(pool)
    elif kv_cache_dtype == "nvfp4_ds_mla":
        pool, stored = _nvfp4_ds_mla_pool(pool)
    cache, stored = pool[:, :BLOCK], stored[:, :BLOCK]
    block_table = (
        torch.randperm(num_blocks, device=DEVICE)[: num_reqs * 47]
        .reshape(num_reqs, 47)
        .int()
    )
    logical = torch.stack(
        [torch.randperm(seq_len, device=DEVICE)[:TOPK] for _ in range(num_tokens)]
    ).int()
    logical.masked_fill_(torch.rand(logical.shape, device=DEVICE) < 0.3, -1)
    logical[1] = -1
    valid = logical >= 0
    req = torch.arange(num_reqs, device=DEVICE).repeat_interleave(query_len).int()
    safe = logical.clamp_min(0).long()
    rows = stored[block_table[req.long()[:, None], safe // BLOCK].long(), safe % BLOCK]
    q = (torch.randn(num_tokens, heads, DIM, device=DEVICE) * 0.5).bfloat16()
    sinks = torch.randn(heads, device=DEVICE) if with_sink else None

    impl = object.__new__(DeepseekV32AmpereMLASparseImpl)
    impl.sinks, impl.scale, impl.kv_lora_rank = sinks, SCALE, RANK
    impl.kv_cache_dtype = kv_cache_dtype
    impl.topk_indices_buffer = logical.clone()
    metadata = DeepseekV32AmpereMLASparseMetadata(
        num_reqs=num_reqs,
        max_query_len=query_len,
        max_seq_len=seq_len,
        num_actual_tokens=num_tokens,
        query_start_loc=torch.zeros(num_reqs + 1, dtype=torch.int32, device=DEVICE),
        slot_mapping=torch.zeros(num_tokens, dtype=torch.int64, device=DEVICE),
        block_table=block_table,
        req_id_per_token=req,
        block_size=BLOCK,
        topk_start=0,
        paged_kv_indices=torch.zeros(
            num_tokens * TOPK, dtype=torch.int32, device=DEVICE
        ),
        paged_kv_indptr=torch.zeros(num_tokens + 1, dtype=torch.int32, device=DEVICE),
    )

    out, _ = impl.forward_mqa(q, cache, metadata, None)  # type: ignore[arg-type]

    expected = _reference(q, rows, valid, sinks)
    # e2m1 latents carry ~1 mantissa bit less than e4m3, but the reference
    # decodes the same stored bytes, so the comparison stays tight.
    torch.testing.assert_close(out.float(), expected, rtol=2**-6, atol=4e-3)


def test_store_nvfp4_ds_mla_writes_interleaved_pages():
    """The SM8x Triton writer must place 352-byte records at stride-correct
    physical rows, skip pad slots, quantize latents within e2m1 bounds, and
    store RoPE and per-tile scales exactly."""
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import store_nvfp4_ds_mla

    torch.manual_seed(0)
    num_blocks = 4
    values = (torch.randn(num_blocks, BLOCK, DIM, device=DEVICE) * 0.5).bfloat16()
    # Pages of other layers sit between this cache's blocks; the writer must
    # address through the cache strides, not assume a contiguous pool.
    pool = torch.zeros(
        num_blocks, 2 * BLOCK, NVFP4_ROW_BYTES, dtype=torch.uint8, device=DEVICE
    )
    cache = pool[:, :BLOCK]
    flat = values.reshape(-1, DIM).float()
    latent = flat[:, :RANK].bfloat16().float()
    rope = flat[:, RANK:]
    slots = torch.arange(num_blocks * BLOCK, device=DEVICE, dtype=torch.int64)
    pad = slots % 7 == 3
    slots = slots.clone()
    slots[pad] = -1

    store_nvfp4_ds_mla(latent.bfloat16(), rope.bfloat16().unsqueeze(1), cache, slots)

    # Interleaved pages of other layers are never touched.
    assert pool[:, BLOCK:].abs().sum() == 0
    # Pad slots are skipped; every other record is written.
    rows = cache.reshape(-1, NVFP4_ROW_BYTES)
    assert (rows[pad].abs().sum(-1) == 0).all()
    assert (rows[~pad].abs().sum(-1) > 0).all()

    wrote = rows[~pad]
    src_latent = latent[~pad]
    src_rope = rope[~pad]
    # Latent region: decode nibbles and scales; RNE e2m1 error is at most the
    # half-spacing of the coarsest grid step (4 -> 6), i.e. 1.0 * scale.
    nib_lo, nib_hi = wrote[:, : RANK // 2] & 0xF, wrote[:, : RANK // 2] >> 4
    mag = _E2M1_VALUES.to(DEVICE)
    deq = torch.stack((mag[(nib_lo & 7).long()], mag[(nib_hi & 7).long()]), -1).flatten(
        -2
    )
    deq = torch.where(
        torch.stack((nib_lo >> 3, nib_hi >> 3), -1).flatten(-2) == 1, -deq, deq
    )
    sf_perm = 8 * (torch.arange(RANK // 16, device=DEVICE) % 4) + (
        torch.arange(RANK // 16, device=DEVICE) // 4
    )
    sf8 = wrote[:, RANK // 2 + 64 :][:, sf_perm].view(torch.float8_e4m3fn)
    sf = sf8.float()
    tiles = src_latent.unflatten(-1, (RANK // 16, 16))
    deq = deq.unflatten(-1, (RANK // 16, 16)) * sf[..., None]
    err = (deq - tiles).abs()
    assert (err <= sf[..., None] + 2e-3).all(), f"latent err {err.max()}"
    # Scale bytes match the kernel's arithmetic exactly (e4m3 RNE of
    # max(amax * 1/6, 2^-9)); RoPE bytes are the unscaled e4m3 of the input.
    exp_sf = torch.clamp(tiles.abs().amax(-1) * (1.0 / 6.0), min=2.0**-9).to(
        torch.float8_e4m3fn
    )
    assert torch.equal(sf8.view(torch.uint8), exp_sf.view(torch.uint8))
    assert torch.equal(
        wrote[:, RANK // 2 : RANK // 2 + 64],
        src_rope.to(torch.float8_e4m3fn).view(torch.uint8),
    )
