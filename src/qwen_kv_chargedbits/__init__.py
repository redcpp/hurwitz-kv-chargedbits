"""Public API for `qwen_kv_chargedbits` — Byte-Exact 2.500 bpw ChargedBits-v2 KV-Cache Compression."""

from __future__ import annotations

from typing import Any

from .primitives import (
    CODEBOOK_HURWITZ4D_PATH,
    CODEBOOK_HURWITZ4D_SHA256,
    INV_LUT_4BIT,
    INV_LUT_8BIT,
    LLOYD_MAX_1D_2BIT,
    LUT_4BIT,
    LUT_8BIT,
    PURE_HURWITZ_256_ALPHA,
    build_balanced_signs,
    build_coprime_permutation,
    build_hadamard_matrix,
    build_hurwitz_orthogonal_64,
    build_mixing_matrix,
    build_reversible_4bit_gate,
    build_reversible_8bit_gate,
    compute_4d_gaussian_mse,
    enumerate_hurwitz_256_pure,
    enumerate_hurwitz_shells,
    generate_hurwitz_4d_vq_codebook,
    get_hurwitz_4d_vq_codebook,
    verify_codebook_sha256,
    verify_shannon_entropy_conservation,
)
from .quantizers import (
    SUPPORTED_METHODS,
    PackedTensor,
    get_kv_axes,
    pack_tensor,
    unpack_tensor,
)

__all__ = [
    # Primitives
    "LUT_4BIT",
    "INV_LUT_4BIT",
    "LUT_8BIT",
    "INV_LUT_8BIT",
    "LLOYD_MAX_1D_2BIT",
    "PURE_HURWITZ_256_ALPHA",
    "CODEBOOK_HURWITZ4D_PATH",
    "CODEBOOK_HURWITZ4D_SHA256",
    "build_reversible_4bit_gate",
    "build_reversible_8bit_gate",
    "build_coprime_permutation",
    "build_balanced_signs",
    "build_hadamard_matrix",
    "build_hurwitz_orthogonal_64",
    "build_mixing_matrix",
    "enumerate_hurwitz_shells",
    "enumerate_hurwitz_256_pure",
    "generate_hurwitz_4d_vq_codebook",
    "get_hurwitz_4d_vq_codebook",
    "compute_4d_gaussian_mse",
    "verify_codebook_sha256",
    "verify_shannon_entropy_conservation",
    # Quantizers
    "SUPPORTED_METHODS",
    "PackedTensor",
    "get_kv_axes",
    "pack_tensor",
    "unpack_tensor",
    # Lazy re-exports from sibling modules (kv_cache)
    "PhysicalQuantizedCacheLayer",
    "PhysicalQuantizedKVCache",
    "main",
]

_LAZY_KV_CACHE_EXPORTS = {"PhysicalQuantizedCacheLayer", "PhysicalQuantizedKVCache"}


def __getattr__(name: str) -> Any:
    if name in _LAZY_KV_CACHE_EXPORTS:
        from . import kv_cache

        return getattr(kv_cache, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main() -> None:
    print(
        f"qwen-kv-chargedbits | methods={len(SUPPORTED_METHODS)} | "
        f"codebook_sha256={CODEBOOK_HURWITZ4D_SHA256}"
    )
