# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend contract for the DeepSeek V3.2-family SM8x sparse MLA route.

CPU-runnable: the backend/metadata/builder classes make no CUDA calls, so the
route's advertised capability matrix is pinned here without a GPU. The kernel
parity test lives in `test_ampere_sparse_mla.py` (SM8x-gated).
"""

import pytest
import torch

from vllm.config import AttentionConfig, VllmConfig
from vllm.model_executor.layers.attention.mla_attention import (
    _prefers_nvfp4_ds_mla,
)
from vllm.models.deepseek_v32.ampere.sparse_mla import (
    DeepseekV32AmpereMLAAttention,
    DeepseekV32AmpereMLASparseBackend,
    DeepseekV32AmpereMLASparseMetadata,
)
from vllm.models.deepseek_v32.attention import DeepseekV32Attention
from vllm.models.deepseek_v32.nvidia.model import _select_dsv32_attn_cls
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.registry import AttentionBackendEnum


def test_backend_contract():
    backend = DeepseekV32AmpereMLASparseBackend
    assert backend.is_mla()
    assert backend.is_sparse()
    assert backend.supports_sink()
    assert not backend.supports_pcp()
    assert not backend.supports_dcp()
    block_sizes = backend.get_supported_kernel_block_sizes()
    assert block_sizes == [MultipleOf(64)]
    for size in block_sizes:
        assert isinstance(size, MultipleOf) and size.base % 64 == 0
    assert backend.get_supported_head_sizes() == [512, 576]
    assert backend.supports_head_size(512)
    assert backend.supports_head_size(576)
    assert not backend.supports_head_size(1024)
    for dtype in ("auto", "bfloat16", "fp8_ds_mla"):
        assert backend.supports_kv_cache_dtype(dtype)
    # Plain fp8 rows need aiter's reader and are not servable on SM8x.
    assert not backend.supports_kv_cache_dtype("fp8")


@pytest.mark.parametrize(
    "capability,expected",
    [
        (DeviceCapability(8, 0), True),
        (DeviceCapability(8, 6), True),
        (DeviceCapability(8, 7), True),
        (DeviceCapability(9, 0), False),
        (DeviceCapability(10, 0), False),
    ],
)
def test_supports_compute_capability(capability, expected):
    assert (
        DeepseekV32AmpereMLASparseBackend.supports_compute_capability(capability)
        is expected
    )


_SM87 = DeviceCapability(8, 7)


def _validate(backend, capability=_SM87, kv_cache_dtype="fp8_ds_mla"):
    return backend.validate_configuration(
        head_size=576,
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_cache_dtype,
        block_size=64,
        use_mla=True,
        has_sink=True,
        use_sparse=True,
        use_mm_prefix=False,
        use_per_head_quant_scales=False,
        device_capability=capability,
        attn_type="decoder",
    )


def test_validate_configuration():
    backend = DeepseekV32AmpereMLASparseBackend
    assert _validate(backend) == []
    invalid = _validate(backend, capability=DeviceCapability(9, 0))
    assert any("compute capability" in reason for reason in invalid)
    invalid = _validate(backend, kv_cache_dtype="fp8")
    assert any("kv_cache_dtype" in reason for reason in invalid)


def test_metadata_fields():
    fields = set(DeepseekV32AmpereMLASparseMetadata.__dataclass_fields__)
    assert {"paged_kv_indices", "paged_kv_indptr"} <= fields


def test_attention_class_backend():
    assert (
        DeepseekV32AmpereMLAAttention.backend_cls is DeepseekV32AmpereMLASparseBackend
    )


@pytest.mark.parametrize(
    "capability,expected",
    [
        (DeviceCapability(8, 7), DeepseekV32AmpereMLAAttention),
        (DeviceCapability(9, 0), DeepseekV32Attention),
    ],
)
def test_select_dsv32_attn_cls(monkeypatch, capability, expected):
    """SM8x binds the Ampere sparse backend by default; other accelerators
    fall back to the base DSA attention class."""
    monkeypatch.setattr(current_platform, "get_device_capability", lambda: capability)
    assert _select_dsv32_attn_cls(VllmConfig()) is expected


def test_prefers_nvfp4_ds_mla_decision():
    """The VLLM_PREFER_NVFP4_DS_MLA_KV override flips only an fp8_ds_mla,
    non-sliding-window layer whose backend declares serves_nvfp4_ds_mla;
    by default the layer keeps fp8_ds_mla."""
    backend = DeepseekV32AmpereMLASparseBackend
    assert not _prefers_nvfp4_ds_mla(backend, "fp8_ds_mla", None, False)
    assert _prefers_nvfp4_ds_mla(backend, "fp8_ds_mla", None, True)
    assert not _prefers_nvfp4_ds_mla(backend, "fp8_ds_mla", 4096, True)
    assert not _prefers_nvfp4_ds_mla(backend, "bfloat16", None, True)
    assert not _prefers_nvfp4_ds_mla(backend, "nvfp4_ds_mla", None, True)

    class NoNvfp4(DeepseekV32AmpereMLASparseBackend):
        serves_nvfp4_ds_mla = False

    assert not _prefers_nvfp4_ds_mla(NoNvfp4, "fp8_ds_mla", None, True)


def test_ampere_backend_validates_nvfp4_ds_mla():
    """The override's target dtype is servable and validates cleanly."""
    backend = DeepseekV32AmpereMLASparseBackend
    assert backend.supports_kv_cache_dtype("nvfp4_ds_mla")
    assert _validate(backend, kv_cache_dtype="nvfp4_ds_mla") == []


@pytest.mark.parametrize(
    "backend",
    [
        AttentionBackendEnum.TRITON_MLA_SPARSE,
        AttentionBackendEnum.FLASHMLA_SPARSE,
    ],
)
def test_select_dsv32_attn_cls_rejects_explicit_backend_on_sm8x(monkeypatch, backend):
    """An explicit attention backend on SM8x fails closed instead of silently
    resolving to a backend that cannot run there."""
    monkeypatch.setattr(
        current_platform, "get_device_capability", lambda: DeviceCapability(8, 7)
    )
    config = VllmConfig(attention_config=AttentionConfig(backend=backend))
    with pytest.raises(ValueError, match="SM8x"):
        _select_dsv32_attn_cls(config)
