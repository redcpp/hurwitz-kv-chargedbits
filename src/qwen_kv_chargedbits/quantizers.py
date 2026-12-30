"""Physical byte-exact 2.500 bpw (6.40x vs FP16) pack/unpack quantizers for PyTorch (MPS & CPU).

Every compressed method stores ONLY:
  - `codes_u8`: contiguous `torch.uint8` tensor (packed 2-bit codes, 4-bit nibbles, or 8-bit 4D codes)
  - `meta_fp16`: contiguous `torch.float16` tensor (scales / means / zeros)

with EXACT physical payload budget `2.500 bpw` (`20 bytes / 64 elements` or `10 bytes / 32 elements`,
`6.40x` compression vs FP16) and bit-exact `to_raw_bytes()` / `from_raw_bytes()` roundtrip proving
zero hidden precision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from .primitives import (
    INV_LUT_4BIT,
    INV_LUT_8BIT,
    LLOYD_MAX_1D_2BIT,
    LUT_4BIT,
    LUT_8BIT,
    build_coprime_permutation,
    build_mixing_matrix,
    enumerate_hurwitz_256_pure,
    get_hurwitz_4d_vq_codebook,
)

AxisType = Literal["per_token", "per_channel"]

SUPPORTED_METHODS: tuple[str, ...] = (
    "fp16",
    "group_int2",
    "group_nf2",
    "kivi_2bit",
    "hadamard_1d_nf2_dualaxis",
    "chargedbits_v0",
    "chargedbits_v2_pertoken",
    "chargedbits_v2_dualaxis",
    "chargedbits_v2_pure_hurwitz",
)

_FP16_MAX: float = 65504.0

_METHOD_GROUP_SIZE: dict[str, int] = {
    "group_int2": 32,
    "group_nf2": 32,
    "kivi_2bit": 64,
    "hadamard_1d_nf2_dualaxis": 64,
    "chargedbits_v0": 64,
    "chargedbits_v2_pertoken": 64,
    "chargedbits_v2_dualaxis": 64,
    "chargedbits_v2_pure_hurwitz": 64,
}

_KV_AXES: dict[str, tuple[AxisType, AxisType]] = {
    "fp16": ("per_token", "per_token"),
    "group_int2": ("per_token", "per_token"),
    "group_nf2": ("per_token", "per_token"),
    "kivi_2bit": ("per_channel", "per_token"),
    "hadamard_1d_nf2_dualaxis": ("per_channel", "per_token"),
    "chargedbits_v0": ("per_token", "per_token"),
    "chargedbits_v2_pertoken": ("per_token", "per_token"),
    "chargedbits_v2_dualaxis": ("per_channel", "per_token"),
    "chargedbits_v2_pure_hurwitz": ("per_channel", "per_token"),
}


def get_kv_axes(method: str) -> tuple[AxisType, AxisType]:
    """Return `(k_axis, v_axis)` for the given quantization method."""
    if method not in _KV_AXES:
        raise ValueError(f"Unsupported quantization method: {method!r}. Expected one of {SUPPORTED_METHODS}.")
    return _KV_AXES[method]


def _expected_storage_shapes(
    method: str,
    axis: AxisType,
    orig_shape: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Compute exact expected `(codes_u8.shape, meta_fp16.shape)` for `(method, axis, orig_shape)`."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method: {method!r}")
    if axis not in ("per_token", "per_channel"):
        raise ValueError(f"Unsupported axis: {axis!r}. Expected 'per_token' or 'per_channel'.")
    if not isinstance(orig_shape, tuple) or len(orig_shape) < 1 or any(
        not isinstance(d, int) or d <= 0 for d in orig_shape
    ):
        raise ValueError(f"orig_shape must be a non-empty tuple of positive ints, got {orig_shape!r}")

    if method == "fp16":
        return (0,), orig_shape

    if axis == "per_channel" and len(orig_shape) < 2:
        raise ValueError(f"axis='per_channel' requires orig_shape.ndim >= 2, got {orig_shape}")

    group_size = _METHOD_GROUP_SIZE[method]
    quant_dim = orig_shape[-1] if axis == "per_token" else orig_shape[-2]
    if quant_dim % group_size != 0:
        raise ValueError(
            f"Method {method!r} with axis={axis!r} requires dimension {quant_dim} "
            f"to be divisible by group_size={group_size} (orig_shape={orig_shape})."
        )

    n_elems = math.prod(orig_shape)
    n_groups = n_elems // group_size
    if group_size == 32:
        # 32 x 2-bit = 8 bytes uint8 + 1 FP16 scale = 10 bytes / 32 elems = 2.500 bpw
        return (n_groups, 8), (n_groups, 1)
    # group_size == 64: 16 bytes uint8 + 2 FP16 metadata values = 20 bytes / 64 elems = 2.500 bpw
    return (n_groups, 16), (n_groups, 2)


@dataclass(frozen=True)
class PackedTensor:
    """Physical byte-exact packed quantized tensor container.

    Enforces strict `uint8` codes and `float16` metadata storage with zero hidden precision.
    """

    method: str
    axis: AxisType
    orig_shape: tuple[int, ...]
    codes_u8: torch.Tensor
    meta_fp16: torch.Tensor

    def __post_init__(self) -> None:
        exp_codes_shape, exp_meta_shape = _expected_storage_shapes(
            self.method, self.axis, self.orig_shape
        )
        if not isinstance(self.codes_u8, torch.Tensor) or not isinstance(self.meta_fp16, torch.Tensor):
            raise ValueError("codes_u8 and meta_fp16 must be torch.Tensor instances")
        if self.codes_u8.dtype != torch.uint8:
            raise ValueError(f"codes_u8 must have dtype=torch.uint8, got {self.codes_u8.dtype}")
        if self.meta_fp16.dtype != torch.float16:
            raise ValueError(f"meta_fp16 must have dtype=torch.float16, got {self.meta_fp16.dtype}")
        if not self.codes_u8.is_contiguous():
            raise ValueError("codes_u8 must be contiguous")
        if not self.meta_fp16.is_contiguous():
            raise ValueError("meta_fp16 must be contiguous")
        if self.codes_u8.device != self.meta_fp16.device:
            raise ValueError(
                f"codes_u8 device ({self.codes_u8.device}) != meta_fp16 device ({self.meta_fp16.device})"
            )
        if tuple(self.codes_u8.shape) != exp_codes_shape:
            raise ValueError(
                f"codes_u8 shape mismatch for {self.method}: expected {exp_codes_shape}, "
                f"got {tuple(self.codes_u8.shape)}"
            )
        if tuple(self.meta_fp16.shape) != exp_meta_shape:
            raise ValueError(
                f"meta_fp16 shape mismatch for {self.method}: expected {exp_meta_shape}, "
                f"got {tuple(self.meta_fp16.shape)}"
            )

    @property
    def payload_bytes(self) -> int:
        return (
            self.codes_u8.numel() * self.codes_u8.element_size()
            + self.meta_fp16.numel() * self.meta_fp16.element_size()
        )

    @property
    def num_elements(self) -> int:
        return math.prod(self.orig_shape)

    @property
    def fp16_reference_bytes(self) -> int:
        return self.num_elements * 2

    @property
    def effective_bpw(self) -> float:
        return (self.payload_bytes * 8.0) / self.num_elements

    @property
    def compression_ratio_vs_fp16(self) -> float:
        return self.fp16_reference_bytes / self.payload_bytes

    def to_raw_bytes(self) -> bytes:
        """Concatenate raw uint8 code bytes + raw float16 metadata bytes (exact physical payload)."""
        codes_bytes = self.codes_u8.detach().cpu().contiguous().numpy().tobytes()
        meta_bytes = self.meta_fp16.detach().cpu().contiguous().numpy().tobytes()
        return codes_bytes + meta_bytes

    @classmethod
    def from_raw_bytes(
        cls,
        raw: bytes,
        method: str,
        axis: AxisType,
        orig_shape: tuple[int, ...],
        device: str | torch.device = "cpu",
    ) -> "PackedTensor":
        """Reconstruct PackedTensor strictly from raw physical bytes (proves zero hidden precision)."""
        shape_tuple = tuple(int(d) for d in orig_shape)
        codes_shape, meta_shape = _expected_storage_shapes(method, axis, shape_tuple)
        codes_count = math.prod(codes_shape)
        meta_count = math.prod(meta_shape)
        codes_nbytes = codes_count  # uint8 = 1 byte
        meta_nbytes = meta_count * 2  # float16 = 2 bytes
        expected_total = codes_nbytes + meta_nbytes
        if len(raw) != expected_total:
            raise ValueError(
                f"Raw payload length mismatch for {method} {shape_tuple}: "
                f"expected {expected_total} bytes, got {len(raw)} bytes."
            )

        target_device = torch.device(device)
        if codes_count == 0:
            codes_u8 = torch.empty(codes_shape, dtype=torch.uint8, device=target_device)
        else:
            codes_np = np.frombuffer(raw, dtype=np.uint8, count=codes_count, offset=0).copy().reshape(codes_shape)
            codes_u8 = torch.from_numpy(codes_np).to(device=target_device).contiguous()

        meta_np = (
            np.frombuffer(raw, dtype=np.float16, count=meta_count, offset=codes_nbytes)
            .copy()
            .reshape(meta_shape)
        )
        meta_fp16 = torch.from_numpy(meta_np).to(device=target_device).contiguous()
        return cls(
            method=method,
            axis=axis,
            orig_shape=shape_tuple,
            codes_u8=codes_u8,
            meta_fp16=meta_fp16,
        )


# ============================================================================
# Per-Device Cached Mathematical Constants (Read-Only, Zero Per-Call Transfers)
# ============================================================================

@dataclass(frozen=True)
class _DeviceAssets:
    lloyd_1d: torch.Tensor       # float32[4]
    lut4: torch.Tensor           # uint8[16]
    inv_lut4: torch.Tensor       # uint8[16]
    lut8: torch.Tensor           # uint8[256]
    inv_lut8: torch.Tensor       # uint8[256]
    perm64: torch.Tensor         # int64[64]
    inv_perm64: torch.Tensor     # int64[64]
    dipole_signs: torch.Tensor   # float32[4, 2]
    m_had: torch.Tensor          # float32[64, 64]
    m_had_t: torch.Tensor        # float32[64, 64]
    cb_vq: torch.Tensor          # float32[256, 4]
    cb_vq_t: torch.Tensor        # float32[4, 256]
    cb_vq_norm2: torch.Tensor    # float32[1, 256]
    cb_pure: torch.Tensor        # float32[256, 4]
    cb_pure_t: torch.Tensor      # float32[4, 256]
    cb_pure_norm2: torch.Tensor  # float32[1, 256]


_DEVICE_CACHE: dict[torch.device, _DeviceAssets] = {}


def _get_device_assets(device: torch.device) -> _DeviceAssets:
    assets = _DEVICE_CACHE.get(device)
    if assets is not None:
        return assets

    perm64_np, inv_perm64_np = build_coprime_permutation(64)
    m_had_np = build_mixing_matrix(dim=64, kind="hadamard").astype(np.float32)
    cb_vq_np = get_hurwitz_4d_vq_codebook().astype(np.float32)
    cb_pure_np = enumerate_hurwitz_256_pure().astype(np.float32)

    m_had = torch.tensor(m_had_np, dtype=torch.float32, device=device).contiguous()
    m_had_t = m_had.transpose(0, 1).contiguous()

    cb_vq = torch.tensor(cb_vq_np, dtype=torch.float32, device=device).contiguous()
    cb_vq_t = cb_vq.transpose(0, 1).contiguous()
    cb_vq_norm2 = (cb_vq * cb_vq).sum(dim=1).unsqueeze(0).contiguous()

    cb_pure = torch.tensor(cb_pure_np, dtype=torch.float32, device=device).contiguous()
    cb_pure_t = cb_pure.transpose(0, 1).contiguous()
    cb_pure_norm2 = (cb_pure * cb_pure).sum(dim=1).unsqueeze(0).contiguous()

    assets = _DeviceAssets(
        lloyd_1d=torch.tensor(LLOYD_MAX_1D_2BIT.astype(np.float32), dtype=torch.float32, device=device),
        lut4=torch.tensor(LUT_4BIT, dtype=torch.uint8, device=device),
        inv_lut4=torch.tensor(INV_LUT_4BIT, dtype=torch.uint8, device=device),
        lut8=torch.tensor(LUT_8BIT, dtype=torch.uint8, device=device),
        inv_lut8=torch.tensor(INV_LUT_8BIT, dtype=torch.uint8, device=device),
        perm64=torch.tensor(perm64_np, dtype=torch.int64, device=device),
        inv_perm64=torch.tensor(inv_perm64_np, dtype=torch.int64, device=device),
        dipole_signs=torch.tensor(
            [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]],
            dtype=torch.float32,
            device=device,
        ),
        m_had=m_had,
        m_had_t=m_had_t,
        cb_vq=cb_vq,
        cb_vq_t=cb_vq_t,
        cb_vq_norm2=cb_vq_norm2,
        cb_pure=cb_pure,
        cb_pure_t=cb_pure_t,
        cb_pure_norm2=cb_pure_norm2,
    )
    _DEVICE_CACHE[device] = assets
    return assets


# ============================================================================
# Bit-Packing & Axis-Reshaping Helpers (100% Vectorized on MPS & CPU)
# ============================================================================

def _to_blocks(x: torch.Tensor, axis: AxisType, group_size: int) -> torch.Tensor:
    """Arrange tensor into contiguous float32 blocks of shape `(n_groups, group_size)`."""
    if axis == "per_channel":
        t = x.transpose(-2, -1).contiguous()
    else:
        t = x.contiguous()
    return t.to(dtype=torch.float32).reshape(-1, group_size)


def _from_blocks(
    blocks: torch.Tensor,
    orig_shape: tuple[int, ...],
    axis: AxisType,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Restore `(n_groups, group_size)` float32 tensor back to `orig_shape` and `out_dtype`."""
    if axis == "per_channel":
        transposed_shape = (*orig_shape[:-2], orig_shape[-1], orig_shape[-2])
        out = blocks.reshape(transposed_shape).transpose(-2, -1).contiguous()
    else:
        out = blocks.reshape(orig_shape)

    if out_dtype == torch.float16:
        out = out.clamp(-_FP16_MAX, _FP16_MAX)
    return out.to(dtype=out_dtype)


def _pack_2bit(codes: torch.Tensor) -> torch.Tensor:
    """Pack 2-bit codes in {0, 1, 2, 3} of shape `(B, G)` into `uint8` `(B, G // 4)`."""
    n_groups = codes.shape[0]
    g4 = codes.to(dtype=torch.uint8).reshape(n_groups, -1, 4)
    packed = (
        torch.bitwise_left_shift(g4[:, :, 0], 6)
        | torch.bitwise_left_shift(g4[:, :, 1], 4)
        | torch.bitwise_left_shift(g4[:, :, 2], 2)
        | g4[:, :, 3]
    )
    return packed.contiguous()


def _unpack_2bit(packed_u8: torch.Tensor) -> torch.Tensor:
    """Unpack `uint8` `(B, G // 4)` into 2-bit codes `{0, 1, 2, 3}` of shape `(B, G)` (`uint8`)."""
    n_groups = packed_u8.shape[0]
    c0 = torch.bitwise_and(torch.bitwise_right_shift(packed_u8, 6), 0x03)
    c1 = torch.bitwise_and(torch.bitwise_right_shift(packed_u8, 4), 0x03)
    c2 = torch.bitwise_and(torch.bitwise_right_shift(packed_u8, 2), 0x03)
    c3 = torch.bitwise_and(packed_u8, 0x03)
    return torch.stack([c0, c1, c2, c3], dim=-1).reshape(n_groups, -1)


def _pack_4bit(nibbles: torch.Tensor) -> torch.Tensor:
    """Pack 4-bit nibbles `{0..15}` of shape `(B, 32)` into `uint8` `(B, 16)`."""
    n_groups = nibbles.shape[0]
    n2 = nibbles.to(dtype=torch.uint8).reshape(n_groups, -1, 2)
    return (
        torch.bitwise_left_shift(n2[:, :, 0], 4) | torch.bitwise_and(n2[:, :, 1], 0x0F)
    ).contiguous()


def _unpack_4bit(packed_u8: torch.Tensor) -> torch.Tensor:
    """Unpack `uint8` `(B, 16)` into 4-bit nibbles `{0..15}` of shape `(B, 32)` (`uint8`)."""
    n_groups = packed_u8.shape[0]
    hi = torch.bitwise_and(torch.bitwise_right_shift(packed_u8, 4), 0x0F)
    lo = torch.bitwise_and(packed_u8, 0x0F)
    return torch.stack([hi, lo], dim=-1).reshape(n_groups, -1)


def _safe_rms(x: torch.Tensor) -> torch.Tensor:
    """Overflow-safe row-wise RMS for `(B, G)` float32 tensor."""
    amax = x.abs().amax(dim=1, keepdim=True)
    safe_amax = torch.where(amax > 0.0, amax, torch.ones_like(amax))
    scaled = x / safe_amax
    return safe_amax * torch.sqrt((scaled * scaled).mean(dim=1, keepdim=True))


def _build_dipole_codebook(
    c_scale: torch.Tensor,
    a_scale: torch.Tensor,
    signs: torch.Tensor,
) -> torch.Tensor:
    """Build ChargedBits-v0 16-state 2D dipole codebook of shape `(B, 16, 2)` strictly from FP16 scales."""
    # signs: (4, 2) -> (1, 4, 2); scales: (B, 1) -> (B, 1, 1)
    s_b = signs.unsqueeze(0)
    cs = c_scale.unsqueeze(-1)
    as_ = a_scale.unsqueeze(-1)

    b0 = s_b * (0.45 * cs)
    b1 = s_b * (1.28 * cs)
    b2 = torch.stack([s_b[:, :, 0] * (0.95 * a_scale), s_b[:, :, 1] * (0.78 * c_scale)], dim=-1)
    b3 = torch.stack([s_b[:, :, 0] * (0.78 * c_scale), s_b[:, :, 1] * (0.95 * a_scale)], dim=-1)
    return torch.cat([b0, b1, b2, b3], dim=1)


# ============================================================================
# Individual Pack / Unpack Implementations
# ============================================================================

def _pack_group_int2(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = blocks.abs().amax(dim=1, keepdim=True)
    amax_fp16 = amax.clamp(0.0, _FP16_MAX).to(torch.float16).contiguous()
    a = amax_fp16.float()
    step = torch.where(a > 0.0, a / 1.5, torch.ones_like(a))
    q = torch.where(
        a > 0.0,
        torch.clamp(torch.round(blocks / step + 1.5), 0.0, 3.0),
        torch.zeros_like(blocks),
    )
    return _pack_2bit(q), amax_fp16


def _unpack_group_int2(codes_u8: torch.Tensor, meta_fp16: torch.Tensor) -> torch.Tensor:
    q = _unpack_2bit(codes_u8).float()
    a = meta_fp16.float()
    return (q - 1.5) * (a / 1.5)


def _pack_group_nf2(blocks: torch.Tensor, assets: _DeviceAssets) -> tuple[torch.Tensor, torch.Tensor]:
    rms = _safe_rms(blocks)
    rms_fp16 = rms.clamp(0.0, _FP16_MAX).to(torch.float16).contiguous()
    r = rms_fp16.float()
    safe_r = torch.where(r > 0.0, r, torch.ones_like(r))
    gn = torch.where(r > 0.0, blocks / safe_r, torch.zeros_like(blocks))
    idx = torch.argmin((gn.unsqueeze(-1) - assets.lloyd_1d.view(1, 1, 4)).abs(), dim=-1)
    return _pack_2bit(idx), rms_fp16


def _unpack_group_nf2(
    codes_u8: torch.Tensor,
    meta_fp16: torch.Tensor,
    assets: _DeviceAssets,
) -> torch.Tensor:
    idx = _unpack_2bit(codes_u8).long()
    r = meta_fp16.float()
    return assets.lloyd_1d[idx] * r


def _pack_kivi_2bit(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mn = blocks.amin(dim=1, keepdim=True)
    mx = blocks.amax(dim=1, keepdim=True)
    mn_fp16 = mn.clamp(-_FP16_MAX, _FP16_MAX).to(torch.float16)
    mn_f = mn_fp16.float()
    scale_raw = ((mx - mn_f).clamp(min=0.0) / 3.0).clamp(0.0, _FP16_MAX)
    scale_fp16 = scale_raw.to(torch.float16)
    scale_f = scale_fp16.float()

    has_range = scale_f > 0.0
    safe_scale = torch.where(has_range, scale_f, torch.ones_like(scale_f))
    q = torch.where(
        has_range,
        torch.clamp(torch.round((blocks - mn_f) / safe_scale), 0.0, 3.0),
        torch.zeros_like(blocks),
    )
    meta_fp16 = torch.cat([mn_fp16, scale_fp16], dim=1).contiguous()
    return _pack_2bit(q), meta_fp16


def _unpack_kivi_2bit(codes_u8: torch.Tensor, meta_fp16: torch.Tensor) -> torch.Tensor:
    q = _unpack_2bit(codes_u8).float()
    mn_f = meta_fp16[:, 0:1].float()
    scale_f = meta_fp16[:, 1:2].float()
    return q * scale_f + mn_f


def _pack_chargedbits_v0(
    blocks: torch.Tensor,
    assets: _DeviceAssets,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_groups = blocks.shape[0]
    bp = blocks[:, assets.perm64]
    abs_b = bp.abs()

    # Exact linear-interpolated 80th percentile on 64 elements: 0.80 * 63 = 50.4
    sorted_abs = torch.sort(abs_b, dim=1).values
    q80 = 0.6 * sorted_abs[:, 50:51] + 0.4 * sorted_abs[:, 51:52]
    core_mask = abs_b <= (q80 * 1.40 + 1e-12)

    amax = abs_b.amax(dim=1, keepdim=True)
    safe_amax = torch.where(amax > 0.0, amax, torch.ones_like(amax))
    bp_scaled_core = (bp / safe_amax) * core_mask.float()
    core_cnt = core_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
    core_rms = safe_amax * torch.sqrt((bp_scaled_core * bp_scaled_core).sum(dim=1, keepdim=True) / core_cnt)

    c_fp16 = core_rms.clamp(0.0, _FP16_MAX).to(torch.float16)
    a_fp16 = amax.clamp(0.0, _FP16_MAX).to(torch.float16)
    meta_fp16 = torch.cat([c_fp16, a_fp16], dim=1).contiguous()

    c_scale = c_fp16.float()
    a_scale = a_fp16.float()
    cb = _build_dipole_codebook(c_scale, a_scale, assets.dipole_signs)  # (B, 16, 2)

    # Overflow-safe distance computation via positive per-block scaling
    pairs = bp.reshape(n_groups, 32, 2)
    inv_norm = (1.0 / safe_amax).unsqueeze(-1)  # (B, 1, 1)
    pairs_n = pairs * inv_norm
    cb_n = cb * inv_norm
    d2 = (pairs_n.unsqueeze(2) - cb_n.unsqueeze(1)).square().sum(dim=-1)  # (B, 32, 16)
    raw_idx = torch.argmin(d2, dim=-1)  # (B, 32) in 0..15

    gated = assets.lut4[raw_idx]
    return _pack_4bit(gated), meta_fp16


def _unpack_chargedbits_v0(
    codes_u8: torch.Tensor,
    meta_fp16: torch.Tensor,
    assets: _DeviceAssets,
) -> torch.Tensor:
    n_groups = codes_u8.shape[0]
    gated = _unpack_4bit(codes_u8).long()
    raw_idx = assets.inv_lut4[gated].long()  # (B, 32)

    c_scale = meta_fp16[:, 0:1].float()
    a_scale = meta_fp16[:, 1:2].float()
    cb = _build_dipole_codebook(c_scale, a_scale, assets.dipole_signs)  # (B, 16, 2)

    gather_idx = raw_idx.unsqueeze(-1).expand(-1, -1, 2)
    rec_pairs = torch.gather(cb, dim=1, index=gather_idx)  # (B, 32, 2)
    rec_perm = rec_pairs.reshape(n_groups, 64)
    return rec_perm[:, assets.inv_perm64]


def _pack_hadamard_1d_nf2(
    blocks: torch.Tensor,
    assets: _DeviceAssets,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Controlled QuaRot/SpinQuant-style ablation at exact 2.500 bpw:
    IDENTICAL to ChargedBits-v2 (Dual-Axis, centering mu, M_64 Hadamard mixing, 2-step
    alternating W.proj scale xi) EXCEPT replacing 4D Hurwitz-256 lattice quantization with
    1D optimal Gaussian Lloyd-Max (4 scalar levels = 2 bits/coord, packed 4 codes/byte).
    """
    mu_fp16 = blocks.mean(dim=1, keepdim=True).clamp(-_FP16_MAX, _FP16_MAX).to(torch.float16)
    centered = blocks - mu_fp16.float()
    z = centered @ assets.m_had_t

    rms = _safe_rms(z)
    is_zero_var = rms < 1e-7
    xi = torch.where(is_zero_var, torch.ones_like(rms), rms.clamp(min=1e-8))

    levels = assets.lloyd_1d.view(1, 1, 4)
    idx = torch.zeros_like(z, dtype=torch.int64)
    xi_raw = torch.zeros_like(rms)
    for _ in range(2):
        zn = z / xi
        idx = torch.argmin((zn.unsqueeze(-1) - levels).abs(), dim=-1)
        c_hat = assets.lloyd_1d[idx]
        denom = (c_hat * c_hat).sum(dim=1, keepdim=True) + 1e-12
        xi_raw = (z * c_hat).sum(dim=1, keepdim=True) / denom
        xi = torch.where(is_zero_var, torch.ones_like(xi_raw), xi_raw.clamp(min=1e-8))

    xi_final = torch.where(is_zero_var, torch.zeros_like(xi_raw), xi_raw)
    xi_fp16 = xi_final.clamp(-_FP16_MAX, _FP16_MAX).to(torch.float16)
    meta_fp16 = torch.cat([mu_fp16, xi_fp16], dim=1).contiguous()
    return _pack_2bit(idx), meta_fp16


def _unpack_hadamard_1d_nf2(
    codes_u8: torch.Tensor,
    meta_fp16: torch.Tensor,
    assets: _DeviceAssets,
) -> torch.Tensor:
    idx = _unpack_2bit(codes_u8).long()
    c_hat = assets.lloyd_1d[idx]
    mu_f = meta_fp16[:, 0:1].float()
    xi_f = meta_fp16[:, 1:2].float()
    return (c_hat * xi_f) @ assets.m_had + mu_f


def _pack_chargedbits_v2(
    blocks: torch.Tensor,
    assets: _DeviceAssets,
    *,
    pure_hurwitz: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_groups = blocks.shape[0]
    cb = assets.cb_pure if pure_hurwitz else assets.cb_vq
    cb_t = assets.cb_pure_t if pure_hurwitz else assets.cb_vq_t
    cb_norm2 = assets.cb_pure_norm2 if pure_hurwitz else assets.cb_vq_norm2

    # 1. Equipotential centering (mu in FP16)
    mu_fp16 = blocks.mean(dim=1, keepdim=True).clamp(-_FP16_MAX, _FP16_MAX).to(torch.float16)
    centered = blocks - mu_fp16.float()

    # 2. Orthogonal incoherent mixing z = centered @ M^T
    z = centered @ assets.m_had_t

    # 3. 2-step alternating exact orthogonal projection W.proj
    rms = _safe_rms(z)
    is_zero_var = rms < 1e-7
    xi = torch.where(is_zero_var, torch.ones_like(rms), rms.clamp(min=1e-8))

    raw_idx = torch.zeros(n_groups * 16, dtype=torch.int64, device=blocks.device)
    xi_raw = torch.zeros_like(rms)
    for _ in range(2):
        zn = (z / xi).reshape(-1, 4)  # (B * 16, 4)
        scores = cb_norm2 - 2.0 * (zn @ cb_t)  # (B * 16, 256) single GEMM
        raw_idx = torch.argmin(scores, dim=1)
        c_hat = cb[raw_idx].reshape(n_groups, 64)
        denom = (c_hat * c_hat).sum(dim=1, keepdim=True) + 1e-12
        xi_raw = (z * c_hat).sum(dim=1, keepdim=True) / denom
        xi = torch.where(is_zero_var, torch.ones_like(xi_raw), xi_raw.clamp(min=1e-8))

    xi_final = torch.where(is_zero_var, torch.zeros_like(xi_raw), xi_raw)
    xi_fp16 = xi_final.clamp(-_FP16_MAX, _FP16_MAX).to(torch.float16)

    # 4. Reversible byte-level Toffoli/CNOT bijection Γ = γ ⊗ γ ∈ S_256
    codes_u8 = assets.lut8[raw_idx].reshape(n_groups, 16).contiguous()
    meta_fp16 = torch.cat([mu_fp16, xi_fp16], dim=1).contiguous()
    return codes_u8, meta_fp16


def _unpack_chargedbits_v2(
    codes_u8: torch.Tensor,
    meta_fp16: torch.Tensor,
    assets: _DeviceAssets,
    *,
    pure_hurwitz: bool,
) -> torch.Tensor:
    n_groups = codes_u8.shape[0]
    cb = assets.cb_pure if pure_hurwitz else assets.cb_vq

    raw_idx = assets.inv_lut8[codes_u8.reshape(-1).long()].long()
    c_hat = cb[raw_idx].reshape(n_groups, 64)
    mu_f = meta_fp16[:, 0:1].float()
    xi_f = meta_fp16[:, 1:2].float()
    return (c_hat * xi_f) @ assets.m_had + mu_f


# ============================================================================
# Public API
# ============================================================================

@torch.no_grad()
def pack_tensor(x: torch.Tensor, method: str, axis: AxisType) -> PackedTensor:
    """Pack a PyTorch tensor into a strictly byte-exact `PackedTensor` on `x.device`."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(x).__name__}")
    orig_shape = tuple(int(d) for d in x.shape)
    _expected_storage_shapes(method, axis, orig_shape)

    if method == "fp16":
        codes_u8 = torch.empty((0,), dtype=torch.uint8, device=x.device)
        meta_fp16 = x.detach().clamp(-_FP16_MAX, _FP16_MAX).to(dtype=torch.float16).contiguous()
        return PackedTensor(
            method="fp16",
            axis=axis,
            orig_shape=orig_shape,
            codes_u8=codes_u8,
            meta_fp16=meta_fp16,
        )

    group_size = _METHOD_GROUP_SIZE[method]
    blocks = _to_blocks(x.detach(), axis, group_size)

    if method == "group_int2":
        codes_u8, meta_fp16 = _pack_group_int2(blocks)
    elif method == "group_nf2":
        assets = _get_device_assets(x.device)
        codes_u8, meta_fp16 = _pack_group_nf2(blocks, assets)
    elif method == "kivi_2bit":
        codes_u8, meta_fp16 = _pack_kivi_2bit(blocks)
    elif method == "hadamard_1d_nf2_dualaxis":
        assets = _get_device_assets(x.device)
        codes_u8, meta_fp16 = _pack_hadamard_1d_nf2(blocks, assets)
    elif method == "chargedbits_v0":
        assets = _get_device_assets(x.device)
        codes_u8, meta_fp16 = _pack_chargedbits_v0(blocks, assets)
    elif method in ("chargedbits_v2_pertoken", "chargedbits_v2_dualaxis"):
        assets = _get_device_assets(x.device)
        codes_u8, meta_fp16 = _pack_chargedbits_v2(blocks, assets, pure_hurwitz=False)
    elif method == "chargedbits_v2_pure_hurwitz":
        assets = _get_device_assets(x.device)
        codes_u8, meta_fp16 = _pack_chargedbits_v2(blocks, assets, pure_hurwitz=True)
    else:
        raise ValueError(f"Unsupported quantization method: {method!r}")

    return PackedTensor(
        method=method,
        axis=axis,
        orig_shape=orig_shape,
        codes_u8=codes_u8,
        meta_fp16=meta_fp16,
    )


@torch.no_grad()
def unpack_tensor(packed: PackedTensor, out_dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Reconstruct a PyTorch tensor strictly from `packed.codes_u8` and `packed.meta_fp16`."""
    if not isinstance(packed, PackedTensor):
        raise TypeError(f"Expected PackedTensor, got {type(packed).__name__}")

    method = packed.method
    if method == "fp16":
        return packed.meta_fp16.to(dtype=out_dtype)

    device = packed.codes_u8.device
    if method == "group_int2":
        blocks = _unpack_group_int2(packed.codes_u8, packed.meta_fp16)
    elif method == "group_nf2":
        assets = _get_device_assets(device)
        blocks = _unpack_group_nf2(packed.codes_u8, packed.meta_fp16, assets)
    elif method == "kivi_2bit":
        blocks = _unpack_kivi_2bit(packed.codes_u8, packed.meta_fp16)
    elif method == "hadamard_1d_nf2_dualaxis":
        assets = _get_device_assets(device)
        blocks = _unpack_hadamard_1d_nf2(packed.codes_u8, packed.meta_fp16, assets)
    elif method == "chargedbits_v0":
        assets = _get_device_assets(device)
        blocks = _unpack_chargedbits_v0(packed.codes_u8, packed.meta_fp16, assets)
    elif method in ("chargedbits_v2_pertoken", "chargedbits_v2_dualaxis"):
        assets = _get_device_assets(device)
        blocks = _unpack_chargedbits_v2(packed.codes_u8, packed.meta_fp16, assets, pure_hurwitz=False)
    elif method == "chargedbits_v2_pure_hurwitz":
        assets = _get_device_assets(device)
        blocks = _unpack_chargedbits_v2(packed.codes_u8, packed.meta_fp16, assets, pure_hurwitz=True)
    else:
        raise ValueError(f"Unsupported quantization method: {method!r}")

    return _from_blocks(blocks, packed.orig_shape, packed.axis, out_dtype)
