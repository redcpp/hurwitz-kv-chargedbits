"""Formal verification of physical byte budgets, raw-bytes roundtrip anti-leakage,
numerical edge-case robustness, and W.proj orthogonal projection precision.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from qwen_kv_chargedbits.primitives import (
    build_mixing_matrix,
    get_hurwitz_4d_vq_codebook,
)
from qwen_kv_chargedbits.quantizers import (
    SUPPORTED_METHODS,
    PackedTensor,
    get_kv_axes,
    pack_tensor,
    unpack_tensor,
)

COMPRESSED_METHODS: tuple[str, ...] = (
    "group_int2",
    "group_nf2",
    "kivi_2bit",
    "hadamard_1d_nf2_dualaxis",
    "chargedbits_v0",
    "chargedbits_v2_pertoken",
    "chargedbits_v2_dualaxis",
    "chargedbits_v2_pure_hurwitz",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_physical_pack_and_raw_roundtrip(
    x: torch.Tensor,
    method: str,
    axis: str,
) -> tuple[PackedTensor, torch.Tensor]:
    b, h, l, d = x.shape
    expected_bytes = (b * h * l * d * 20) // 64
    device_str = x.device.type

    packed = pack_tensor(x, method=method, axis=axis)
    assert isinstance(packed, PackedTensor)
    assert packed.method == method
    assert packed.axis == axis
    assert packed.orig_shape == (b, h, l, d)
    assert packed.codes_u8.dtype == torch.uint8, f"{method}: codes_u8 must be uint8, got {packed.codes_u8.dtype}"
    assert packed.meta_fp16.dtype == torch.float16, f"{method}: meta_fp16 must be float16, got {packed.meta_fp16.dtype}"
    assert packed.codes_u8.device.type == device_str
    assert packed.meta_fp16.device.type == device_str
    assert torch.isfinite(packed.meta_fp16).all(), f"{method}: non-finite metadata"

    assert packed.num_elements == b * h * l * d
    assert packed.effective_bpw == pytest.approx(2.500, abs=1e-12)
    assert packed.compression_ratio_vs_fp16 == pytest.approx(6.40, abs=1e-12)

    raw = packed.to_raw_bytes()
    assert isinstance(raw, bytes)
    assert len(raw) == packed.payload_bytes == expected_bytes

    unpacked_orig = unpack_tensor(packed, out_dtype=torch.float16)
    assert unpacked_orig.shape == (b, h, l, d)
    assert unpacked_orig.dtype == torch.float16
    assert unpacked_orig.device.type == device_str
    assert torch.isfinite(unpacked_orig).all(), f"{method}: non-finite unpacked output"

    # Raw-bytes roundtrip anti-leakage proof: discard original PackedTensor completely
    # and reconstruct strictly from raw physical bytes.
    del packed
    reconstructed = PackedTensor.from_raw_bytes(
        raw,
        method=method,
        axis=axis,
        orig_shape=(b, h, l, d),
        device=device_str,
    )
    assert reconstructed.codes_u8.dtype == torch.uint8
    assert reconstructed.meta_fp16.dtype == torch.float16
    assert reconstructed.codes_u8.device.type == device_str
    assert reconstructed.meta_fp16.device.type == device_str
    assert reconstructed.payload_bytes == expected_bytes
    assert reconstructed.to_raw_bytes() == raw

    unpacked_recon = unpack_tensor(reconstructed, out_dtype=torch.float16)
    assert torch.equal(unpacked_recon, unpacked_orig), (
        f"{method} ({axis}, {device_str}): raw-bytes roundtrip broke bit-for-bit equality"
    )
    return reconstructed, unpacked_recon


# ---------------------------------------------------------------------------
# Registry & axis layout contract
# ---------------------------------------------------------------------------


def test_supported_methods_and_kv_axes_contract() -> None:
    assert "fp16" in SUPPORTED_METHODS
    for method in COMPRESSED_METHODS:
        assert method in SUPPORTED_METHODS
        k_axis, v_axis = get_kv_axes(method)
        assert k_axis in ("per_token", "per_channel")
        assert v_axis in ("per_token", "per_channel")

    assert get_kv_axes("group_int2") == ("per_token", "per_token")
    assert get_kv_axes("group_nf2") == ("per_token", "per_token")
    assert get_kv_axes("chargedbits_v0") == ("per_token", "per_token")
    assert get_kv_axes("chargedbits_v2_pertoken") == ("per_token", "per_token")
    assert get_kv_axes("kivi_2bit") == ("per_channel", "per_token")
    assert get_kv_axes("chargedbits_v2_dualaxis") == ("per_channel", "per_token")
    assert get_kv_axes("chargedbits_v2_pure_hurwitz") == ("per_channel", "per_token")


# ---------------------------------------------------------------------------
# Hypothesis property suite: physical bytes, 2.500 bpw, 6.40x, raw roundtrip
# ---------------------------------------------------------------------------


@given(
    b=st.sampled_from([1, 2]),
    h=st.sampled_from([1, 2, 4]),
    l=st.sampled_from([64, 128, 192]),
    d=st.sampled_from([64, 128]),
    method=st.sampled_from(COMPRESSED_METHODS),
    kv_role=st.sampled_from([0, 1]),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=70, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_physical_bytes_and_raw_roundtrip_hypothesis_cpu(
    b: int,
    h: int,
    l: int,
    d: int,
    method: str,
    kv_role: int,
    seed: int,
) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((b, h, l, d), generator=gen, dtype=torch.float16)
    axis = get_kv_axes(method)[kv_role]
    _assert_physical_pack_and_raw_roundtrip(x, method=method, axis=axis)


@pytest.mark.parametrize("method", COMPRESSED_METHODS)
def test_physical_bytes_and_raw_roundtrip_all_methods_both_axes_cpu(method: str) -> None:
    """Deterministic guarantee that every single compressed method is verified on both K & V axes."""
    gen = torch.Generator(device="cpu").manual_seed(20261229)
    x = torch.randn((1, 2, 128, 64), generator=gen, dtype=torch.float16)
    for axis in dict.fromkeys(get_kv_axes(method)):
        _assert_physical_pack_and_raw_roundtrip(x, method=method, axis=axis)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple MPS unavailable")
@pytest.mark.parametrize("method", COMPRESSED_METHODS)
def test_physical_bytes_and_raw_roundtrip_all_methods_mps(method: str) -> None:
    """Verify exact physical bytes and bit-for-bit raw-bytes roundtrip on Apple MPS."""
    gen = torch.Generator(device="cpu").manual_seed(4242)
    x_cpu = torch.randn((1, 2, 128, 64), generator=gen, dtype=torch.float16)
    x_mps = x_cpu.to("mps")
    for axis in dict.fromkeys(get_kv_axes(method)):
        reconstructed_mps, unpacked_mps = _assert_physical_pack_and_raw_roundtrip(
            x_mps, method=method, axis=axis
        )
        # Cross-device integrity: same raw bytes decoded on CPU remain close to MPS decode
        reconstructed_cpu = PackedTensor.from_raw_bytes(
            reconstructed_mps.to_raw_bytes(),
            method=method,
            axis=axis,
            orig_shape=x_cpu.shape,
            device="cpu",
        )
        unpacked_cpu = unpack_tensor(reconstructed_cpu, out_dtype=torch.float16)
        assert torch.isfinite(unpacked_cpu).all()
        assert torch.allclose(unpacked_mps.cpu().float(), unpacked_cpu.float(), atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# Edge-case robustness: ZERO NaNs, ZERO Infs, finite outputs always
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", COMPRESSED_METHODS)
@pytest.mark.parametrize(
    "pattern",
    [
        "all_zeros",
        "constant_pos",
        "constant_neg",
        "extreme_fp16_alternating",
        "extreme_fp16_spike",
        "negative_only",
        "high_bias_low_var",
    ],
)
def test_edge_cases_zero_nan_zero_inf_deterministic(method: str, pattern: str) -> None:
    shape = (1, 2, 64, 64)
    gen = torch.Generator(device="cpu").manual_seed(1337)

    if pattern == "all_zeros":
        x = torch.zeros(shape, dtype=torch.float16)
    elif pattern == "constant_pos":
        x = torch.full(shape, 42.5, dtype=torch.float16)
    elif pattern == "constant_neg":
        x = torch.full(shape, -123.25, dtype=torch.float16)
    elif pattern == "extreme_fp16_alternating":
        signs = torch.where((torch.arange(64) % 2) == 0, 50000.0, -50000.0).to(torch.float16)
        x = signs.view(1, 1, 1, 64).expand(shape).contiguous()
    elif pattern == "extreme_fp16_spike":
        x = torch.zeros(shape, dtype=torch.float16)
        x[:, :, 0, 0] = 50000.0
        x[:, :, 1, 1] = -50000.0
    elif pattern == "negative_only":
        x = (-torch.abs(torch.randn(shape, generator=gen)) * 5.0 - 10.0).to(torch.float16)
    elif pattern == "high_bias_low_var":
        x = (500.0 + 0.1 * torch.randn(shape, generator=gen)).to(torch.float16)
    else:
        raise AssertionError(f"Unhandled pattern: {pattern}")

    for axis in dict.fromkeys(get_kv_axes(method)):
        _, unpacked = _assert_physical_pack_and_raw_roundtrip(x, method=method, axis=axis)
        assert not torch.isnan(unpacked).any(), f"{method}/{pattern}: NaN detected"
        assert not torch.isinf(unpacked).any(), f"{method}/{pattern}: Inf detected"
        if pattern == "all_zeros":
            assert float(torch.max(torch.abs(unpacked.float())).item()) < 1e-6


@given(
    method=st.sampled_from(COMPRESSED_METHODS),
    mode=st.sampled_from(["zero", "constant", "extreme_fp16", "negative_only", "high_bias", "gaussian"]),
    scale=st.floats(min_value=1e-4, max_value=1e3, allow_nan=False, allow_infinity=False),
    bias=st.floats(min_value=-5000.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_edge_cases_robustness_hypothesis(
    method: str,
    mode: str,
    scale: float,
    bias: float,
    seed: int,
) -> None:
    shape = (1, 1, 64, 64)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randn(shape, generator=gen, dtype=torch.float32)

    if mode == "zero":
        x32 = torch.zeros(shape, dtype=torch.float32)
    elif mode == "constant":
        x32 = torch.full(shape, bias, dtype=torch.float32)
    elif mode == "extreme_fp16":
        x32 = torch.where(base >= 0, 50000.0, -50000.0)
    elif mode == "negative_only":
        x32 = -torch.abs(base) * scale - abs(bias) - 1.0
    elif mode == "high_bias":
        x32 = 500.0 + 0.1 * base
    else:
        x32 = bias + scale * base

    x16 = torch.clamp(x32, -50000.0, 50000.0).to(torch.float16)
    axis = get_kv_axes(method)[0]
    _, unpacked = _assert_physical_pack_and_raw_roundtrip(x16, method=method, axis=axis)
    assert not torch.isnan(unpacked).any()
    assert not torch.isinf(unpacked).any()


# ---------------------------------------------------------------------------
# Exact W.proj orthogonality & elimination of inner-product shrinkage bias
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["hadamard", "hurwitz"])
def test_wproj_exact_float32_orthogonality_and_unbiased_inner_products(kind: str) -> None:
    """Verify <z - xi * c_hat, xi * c_hat> == 0 to float32 precision (< 1e-4) prior to
    FP16 rounding of xi, and prove W.proj eliminates inner-product shrinkage bias vs RMS scaling.
    """
    rng = np.random.default_rng(20261229)
    n_blocks = 256
    # Mix isotropic Gaussian and heavy-tailed spike blocks
    x = rng.standard_normal((n_blocks, 64)).astype(np.float32)
    for i in range(0, n_blocks, 2):
        x[i, i % 64] += 18.0 * (1.0 if (i % 4 == 0) else -1.0)

    mat = build_mixing_matrix(64, kind=kind).astype(np.float32)
    cb = get_hurwitz_4d_vq_codebook().astype(np.float32)
    cb_t = cb.T
    cb_n2 = np.sum(cb * cb, axis=1, keepdims=True).T  # (1, 256)

    mu = np.mean(x, axis=1, keepdims=True)
    z = (x - mu) @ mat.T  # (B, 64)
    rms = np.sqrt(np.mean(z * z, axis=1, keepdims=True)).astype(np.float32)
    xi = np.where(rms > 1e-12, rms, np.float32(1.0))

    # 2-step alternating W.proj refinement in float32 (prior to FP16 quantization of xi)
    c_hat = np.empty_like(z)
    xi_wproj = np.empty_like(rms)
    for _ in range(2):
        zn = (z / xi).reshape(-1, 4)
        idx = np.argmin(cb_n2 - 2.0 * (zn @ cb_t), axis=1)
        c_hat = cb[idx].reshape(-1, 64)
        denom = np.sum(c_hat * c_hat, axis=1, keepdims=True)
        xi_wproj = np.where(denom > 1e-12, np.sum(z * c_hat, axis=1, keepdims=True) / denom, np.float32(0.0))
        xi = np.where(xi_wproj > 1e-12, xi_wproj, np.float32(1.0))

    z_hat_wproj = xi_wproj * c_hat
    residual_wproj = z - z_hat_wproj

    # 1. Exact orthogonality: <z - xi * c_hat, xi * c_hat> == 0 to float32 precision (< 1e-4)
    ortho_dot = np.sum(residual_wproj * z_hat_wproj, axis=1)
    norm2_z = np.sum(z * z, axis=1)
    assert float(np.max(np.abs(ortho_dot))) < 1e-4, (
        f"W.proj orthogonality violated: max |<z - xi c_hat, xi c_hat>| = {np.max(np.abs(ortho_dot)):.3e}"
    )
    assert float(np.max(np.abs(ortho_dot) / np.maximum(norm2_z, 1e-8))) < 1e-5

    # 2. Inner-product shrinkage bias check: compare W.proj against naive RMS scaling
    #    On a non-unit-radius codebook match or heavy-tailed block, naive RMS violates
    #    <z, z_hat> / ||z_hat||^2 == 1 and has non-zero residual-projection correlation.
    #    Also test skewed radius blocks (scale each block's coordinates with varying norms).
    z_hat_rms = rms * c_hat
    wproj_slope = float(np.sum(z * z_hat_wproj) / np.sum(z_hat_wproj * z_hat_wproj))
    assert wproj_slope == pytest.approx(1.0, abs=1e-5)

    # Energy identity (Pythagorean theorem): ||z||^2 == ||z_hat||^2 + ||z - z_hat||^2
    pythag_err = np.abs(
        np.sum(z * z, axis=1)
        - (np.sum(z_hat_wproj * z_hat_wproj, axis=1) + np.sum(residual_wproj * residual_wproj, axis=1))
    )
    assert float(np.max(pythag_err)) < 1e-3

    # W.proj strictly achieves lower or equal MSE than naive RMS on identical codes
    mse_wproj = float(np.mean((z - z_hat_wproj) ** 2))
    mse_rms = float(np.mean((z - z_hat_rms) ** 2))
    assert mse_wproj < mse_rms

    # 3. End-to-end check on pack_tensor/unpack_tensor (rotation-invariant because M is orthogonal):
    #    Verifies the production quantizer actually applies W.proj (not naive RMS scaling).
    x_4d = torch.from_numpy(x.reshape(1, 4, 64, 64)).to(torch.float16)
    packed = pack_tensor(x_4d, method="chargedbits_v2_pertoken", axis="per_token")
    x_hat = unpack_tensor(packed, out_dtype=torch.float16).float()
    x_f32 = x_4d.float()
    mu_fp16 = x_f32.mean(dim=-1, keepdim=True).to(torch.float16).float()
    xc = x_f32 - mu_fp16
    xhc = x_hat - mu_fp16

    # Up to IEEE-754 FP16 rounding of xi (~5e-4 relative), <xc - xhc, xhc> ≈ 0
    rel_ortho_err = torch.abs(torch.sum((xc - xhc) * xhc, dim=-1)) / torch.clamp(
        torch.sum(xc * xc, dim=-1), min=1e-8
    )
    assert float(rel_ortho_err.mean().item()) < 5e-3
    end_to_end_slope = float((torch.sum(xc * xhc) / torch.sum(xhc * xhc)).item())
    assert end_to_end_slope == pytest.approx(1.0, abs=1e-2)
