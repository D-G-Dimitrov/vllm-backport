# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sink-capable sparse MLA for the DeepSeek V3.2 family on SM8x.

FlashMLA needs SM90+, so SM8x runs the ROCm BF16 Triton sparse MLA kernels,
which already take ``attn_sink`` and are plain Triton (``rocm_sparse_attn_
fp8_ds_mla`` / ``rocm_sparse_attn_prefill``). The AITER dispatch of the ROCm
backend is not inherited. Top-k rows are packed and counted before each read,
as on the ROCm DFly draft path, so any indexer row layout works. An
``fp8_ds_mla`` cache holds the 656-byte records, which the DeepSeek V4
single-pass Triton kernel reads with a table decode instead of native fp8.

This is the routing basis for models whose sparse-MLA layers want learnable
sinks (e.g. the ERNIE 5.5 DSA layers), and for running the family on
Ampere/Ada (sm80/sm86/sm89) at all. With ``VLLM_PREFER_NVFP4_DS_MLA_KV=1``
these layers serve the half-size 352-byte ``nvfp4_ds_mla`` records instead
of the 656-byte fp8 ones (the engine-wide dtype stays ``fp8_ds_mla``),
trading one mantissa level of latent precision for ~1.6x KV-cache tokens.
"""

from dataclasses import dataclass
from typing import ClassVar, cast

import torch

from vllm import _custom_ops as ops
from vllm.config.cache import CacheDType
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.models.deepseek_v32.attention import DeepseekV32Attention
from vllm.models.hy_v4.amd.aiter_mla_sparse import pack_live_indices_
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionCGSupport, AttentionLayer, MultipleOf
from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
    ROCMAiterMLASparseBackend,
    ROCMAiterMLASparseImpl,
    triton_convert_req_index_to_global_index,
)
from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    rocm_sparse_attn_fp8_ds_mla,
    rocm_sparse_attn_nvfp4_ds_mla,
    rocm_sparse_attn_prefill,
    store_nvfp4_ds_mla,
)


@dataclass(kw_only=True)
class DeepseekV32AmpereMLASparseMetadata(SparseMLACommonMetadata):
    # Ragged physical KV rows per query token, filled by the impl.
    paged_kv_indices: torch.Tensor | None = None
    paged_kv_indptr: torch.Tensor | None = None


class DeepseekV32AmpereMLASparseMetadataBuilder(
    SparseMLACommonMetadataBuilder[DeepseekV32AmpereMLASparseMetadata]
):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    metadata_cls = DeepseekV32AmpereMLASparseMetadata

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        layer = vllm_config.compilation_config.static_forward_context[layer_names[0]]
        assert layer.topk_buffer_width is not None
        self.topk_tokens = layer.topk_buffer_width
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.paged_kv_indices = torch.zeros(
            max_tokens * self.topk_tokens, dtype=torch.int32, device=device
        )
        self.paged_kv_indptr = torch.zeros(
            max_tokens + 1, dtype=torch.int32, device=device
        )

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(
            common_prefix_len, common_attn_metadata, fast_build=fast_build
        )
        metadata.paged_kv_indices = self.paged_kv_indices
        metadata.paged_kv_indptr = self.paged_kv_indptr
        return metadata


class DeepseekV32AmpereMLASparseImpl(ROCMAiterMLASparseImpl):
    """Triton sparse MLA with learnable sinks, without AITER."""

    def __init__(self, *args, kv_cache_dtype: str, **kwargs) -> None:
        if (
            kv_cache_dtype
            not in DeepseekV32AmpereMLASparseBackend.supported_kv_cache_dtypes
        ):
            raise ValueError(
                "DeepSeek V3.2 sparse MLA on SM8x requires a BF16, "
                "fp8_ds_mla, or nvfp4_ds_mla KV cache, got "
                f"kv_cache_dtype={kv_cache_dtype}"
            )
        # The ROCm impl ties fp8_ds_mla/nvfp4_ds_mla to AITER's reader
        # (gfx950) and ShardQ; this route reads the records with the
        # SM8x Triton kernels instead.
        base_dtype = (
            "auto"
            if kv_cache_dtype in ("fp8_ds_mla", "nvfp4_ds_mla")
            else kv_cache_dtype
        )
        super().__init__(*args, kv_cache_dtype=base_dtype, **kwargs)
        self.kv_cache_dtype = kv_cache_dtype
        if (
            kv_cache_dtype == "nvfp4_ds_mla"
            and not current_platform.has_device_capability((10, 0))
        ):
            # The base impl derives this from the "auto" dtype, but a dense-MHA
            # prefill on a prefix-cache hit would route into the SM100-only
            # cp_gather_and_upconvert_nvfp4_kv_cache gather and hard-crash on
            # sub-SM100 parts.
            self.supports_dense_mha_prefill = False
        if self.dcp_world_size > 1 or self.pcp_world_size > 1:
            raise NotImplementedError(
                "DeepSeek V3.2 sparse MLA on SM8x does not support context parallelism"
            )

    def do_kv_cache_update(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
        skip_scale: bool = False,
    ) -> None:
        if kv_cache_dtype == "nvfp4_ds_mla":
            # The inherited route ends in the CUDA concat_and_cache_mla op,
            # whose nvfp4 branch requires SM100; pack the records with the
            # portable Triton writer on SM8x instead. k_scale is unused:
            # nvfp4 carries per-16-element scales inside each record.
            if kv_cache.numel() == 0:
                return
            store_nvfp4_ds_mla(kv_c_normed, k_pe, kv_cache, slot_mapping.flatten())
            return
        return super().do_kv_cache_update(
            kv_c_normed,
            k_pe,
            kv_cache,
            slot_mapping,
            kv_cache_dtype,
            k_scale,
            skip_scale,
        )

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: DeepseekV32AmpereMLASparseMetadata,  # type: ignore[override]
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(q, tuple):
            ql_nope, q_pe = q
            q = self.q_concat_buffer[: ql_nope.shape[0]]
            ops.concat_mla_q(ql_nope, q_pe, q)
        q = cast(torch.Tensor, q)
        num_tokens, num_heads, head_dim = q.shape
        kv, block_stride_rows = flat_kv_row_view(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )
        assert self.topk_indices_buffer is not None
        assert attn_metadata.paged_kv_indptr is not None
        assert attn_metadata.paged_kv_indices is not None
        start = attn_metadata.topk_start
        topk = self.topk_indices_buffer[start : start + num_tokens]
        # The ragged kernels read each row's first `indptr` delta entries.
        indptr = attn_metadata.paged_kv_indptr[: num_tokens + 1]
        torch.cumsum(pack_live_indices_(topk), dim=0, out=indptr[1:])
        triton_convert_req_index_to_global_index(
            attn_metadata.req_id_per_token[:num_tokens],
            attn_metadata.block_table,
            topk,
            indptr,
            attn_metadata.paged_kv_indices,
            BLOCK_SIZE=attn_metadata.block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=topk.shape[1],
        )
        output = torch.empty(
            (num_tokens, num_heads, self.kv_lora_rank), dtype=q.dtype, device=q.device
        )
        # Single pass for decode rows too: the split-K decodes reduce over a
        # power-of-two row width or read the DeepSeek V4 packed record.
        if self.kv_cache_dtype == "fp8_ds_mla":
            rocm_sparse_attn_fp8_ds_mla(
                q,
                kv,
                attn_metadata.paged_kv_indices,
                indptr,
                self.scale,
                self._attn_sink(q),
                output,
            )
            return output, None
        if self.kv_cache_dtype == "nvfp4_ds_mla":
            rocm_sparse_attn_nvfp4_ds_mla(
                q,
                kv,
                attn_metadata.paged_kv_indices,
                indptr,
                self.scale,
                self._attn_sink(q),
                output,
            )
            return output, None
        rocm_sparse_attn_prefill(
            q=q,
            kv=kv.unsqueeze(1),
            indices=None,
            topk_length=None,
            scale=self.scale,
            head_dim=head_dim,
            nope_head_dim=self.kv_lora_rank,
            rope_head_dim=head_dim - self.kv_lora_rank,
            attn_sink=self._attn_sink(q),
            output=output,
            ragged_indices=attn_metadata.paged_kv_indices,
            ragged_indptr=indptr,
        )
        return output, None


class DeepseekV32AmpereMLASparseBackend(ROCMAiterMLASparseBackend):
    # Keeps the inherited name: shared MLA code (indexer warmups, JIT) keys
    # the row-addressed KV cache view off it.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8_ds_mla",
        "nvfp4_ds_mla",
    ]
    # With VLLM_PREFER_NVFP4_DS_MLA_KV=1, MLAAttention serves these layers'
    # KV as 352-byte nvfp4_ds_mla records while the engine-wide dtype stays
    # fp8_ds_mla (draft/SWA/indexer layers keep the 656-byte format).
    serves_nvfp4_ds_mla: ClassVar[bool] = True

    @staticmethod
    def get_metadata_cls() -> type[DeepseekV32AmpereMLASparseMetadata]:  # type: ignore[override]
        return DeepseekV32AmpereMLASparseMetadata

    @staticmethod
    def get_builder_cls() -> type[DeepseekV32AmpereMLASparseMetadataBuilder]:  # type: ignore[override]
        return DeepseekV32AmpereMLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type[DeepseekV32AmpereMLASparseImpl]:
        return DeepseekV32AmpereMLASparseImpl

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # The DSA pages are 64 tokens wide, so every kernel block is 64-aligned.
        return [MultipleOf(64)]

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [512, 576]

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 8

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_pcp(cls) -> bool:
        return False

    @classmethod
    def supports_dcp(cls) -> bool:
        return False


class DeepseekV32AmpereMLAAttention(DeepseekV32Attention):
    """DeepSeek V3.2-family attention: ROCm Triton path on CUDA Ampere/Ada."""

    backend_cls = DeepseekV32AmpereMLASparseBackend
