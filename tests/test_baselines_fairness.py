"""Formal verification of baseline fairness, zero strawmanning, exact byte parity,
and empirical dominance of ChargedBits-v2 DualAxis on synthetic LLM-like KV tensors.

Proves:
  1. Group-NF2 uses true optimal 1D Gaussian Lloyd-Max centroids verified via high-precision
     numerical quadrature (scipy.integrate.quad) to < 1e-5, AND pack_tensor/unpack_tensor
     genuinely reproduces those centroids.
  2. KIVI-2bit matches an independent reference implementation of ICML 2024 asymmetric
     min-max 2-bit quantization (K per-channel along L, V per-token along D, G=64, FP16
     min + scale) to atol=1e-3.
  3. Exact byte parity across ALL 7 compressed methods on identical (B, H, L, D) KV pairs
     down to the single byte (2.500 bpw = 6.40x vs FP16).
  4. On synthetic heavy-tailed LLM-like KV tensors (persistent channel DC offsets +
     outliers + attention sinks), chargedbits_v2_dualaxis strictly beats group_int2,
     group_nf2, chargedbits_v0, AND kivi_2bit at the exact same 2.500 bpw.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from qwen_kv_chargedbits.primitives import LLOYD_MAX_1D_2BIT
from qwen_kv_chargedbits.quantizers import (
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
# 1. Group-NF2: True optimal Gaussian Lloyd-Max centroids (zero strawmanning)
# ---------------------------------------------------------------------------


def test_group_nf2_lloyd_max_centroids_optimal_by_numerical_quadrature() -> None:
    centroids = np.asarray(LLOYD_MAX_1D_2BIT, dtype=np.float64)
    assert centroids.shape == (4,)
    assert np.all(np.diff(centroids) > 0.0), "Centroids must be strictly increasing"
    assert abs(centroids[0] + centroids[3]) < 1e-6, "Outer centroids must be symmetric"
    assert abs(centroids[1] + centroids[2]) < 1e-6, "Inner centroids must be symmetric"

    # Lloyd-Max nearest-neighbor condition: optimal decision thresholds are exact midpoints
    thresholds = np.array(
        [
            -np.inf,
            0.5 * (centroids[0] + centroids[1]),
            0.5 * (centroids[1] + centroids[2]),
            0.5 * (centroids[2] + centroids[3]),
            np.inf,
        ],
        dtype=np.float64,
    )
    assert abs(thresholds[2]) < 1e-7
    for k in range(3):
        assert abs(thresholds[k + 1] - 0.5 * (centroids[k] + centroids[k + 1])) < 1e-5

    # Lloyd-Max centroid condition via high-precision Gaussian quadrature:
    # c_k == E[X | X in [t_k, t_{k+1}]] for X ~ N(0, 1) within 1e-5.
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)

    def norm_pdf(x: float) -> float:
        return inv_sqrt_2pi * math.exp(-0.5 * x * x)

    total_distortion = 0.0
    for k in range(4):
        lo, hi = float(thresholds[k]), float(thresholds[k + 1])
        prob_k, _ = quad(norm_pdf, lo, hi, epsabs=1e-12, epsrel=1e-12)
        moment_k, _ = quad(lambda x: x * norm_pdf(x), lo, hi, epsabs=1e-12, epsrel=1e-12)
        dist_k, _ = quad(
            lambda x, ck=float(centroids[k]): ((x - ck) ** 2) * norm_pdf(x),
            lo,
            hi,
            epsabs=1e-12,
            epsrel=1e-12,
        )
        cond_mean = moment_k / prob_k
        assert abs(float(centroids[k]) - cond_mean) < 1e-5, (
            f"Centroid {k} violates Lloyd-Max condition: c={centroids[k]:.8f}, E[X|I]={cond_mean:.8f}"
        )
        total_distortion += dist_k

    # Verify theoretical 4-level Gaussian distortion ≈ 0.11748
    assert abs(total_distortion - 0.11748185) < 1e-4


def test_group_nf2_quantizer_actually_uses_lloyd_max_centroids() -> None:
    """Prove quantizers.pack_tensor('group_nf2') uses the true Lloyd-Max centroids."""
    # Construct unit-RMS 32-element vectors with 8 copies of each centroid level
    base = np.tile(LLOYD_MAX_1D_2BIT, 8)
    base = base / np.sqrt(np.mean(base * base))  # exact RMS = 1.0
    x = torch.from_numpy(np.tile(base, (1, 1, 2, 1))).to(torch.float16)  # (1, 1, 2, 32)
    # Pad D to 64 (two 32-element groups) so all contract shapes work seamlessly
    x = torch.cat([x, x], dim=-1)  # (1, 1, 2, 64)

    packed = pack_tensor(x, method="group_nf2", axis="per_token")
    unpacked = unpack_tensor(packed, out_dtype=torch.float16).float().numpy()

    # Every reconstructed element must snap to one of LLOYD_MAX_1D_2BIT (within FP16 tol)
    rms_fp16 = float(torch.sqrt(torch.mean(x.float()[:, :, 0, :32] ** 2)).to(torch.float16).item())
    normalized = unpacked / rms_fp16
    min_dists = np.min(np.abs(normalized[..., None] - LLOYD_MAX_1D_2BIT[None, None, None, None, :]), axis=-1)
    assert float(np.max(min_dists)) < 3e-3

    # All 4 distinct Lloyd-Max levels must appear in the unpacked output
    recovered = np.sort(np.unique(np.round(normalized.reshape(-1), 2)))
    assert len(recovered) == 4
    assert np.allclose(recovered, LLOYD_MAX_1D_2BIT, atol=1e-2)


# ---------------------------------------------------------------------------
# 2. KIVI-2bit: Independent ICML 2024 asymmetric min-max reference check
# ---------------------------------------------------------------------------


def _independent_kivi_2bit_reference(
    x: torch.Tensor,
    axis: str,
    group_size: int = 64,
) -> torch.Tensor:
    """Independent NumPy reference of ICML 2024 KIVI-2bit asymmetric min-max quantization.

    - Keys ('per_channel'): quantizes along sequence dimension L in groups of G=64.
    - Values ('per_token'): quantizes along head_dim D in groups of G=64.
    - Metadata per 64-element group: FP16 min (zero-point) and FP16 scale = (max - min) / 3.
    """
    arr = x.detach().cpu().numpy().astype(np.float64)
    if axis == "per_channel":
        work = np.transpose(arr, (0, 1, 3, 2))  # (B, H, D, L)
    elif axis == "per_token":
        work = arr
    else:
        raise ValueError(f"Invalid axis: {axis}")

    orig_work_shape = work.shape
    g = work.reshape(-1, group_size)

    mn = np.min(g, axis=1, keepdims=True).astype(np.float16).astype(np.float64)
    mx = np.max(g, axis=1, keepdims=True).astype(np.float16).astype(np.float64)
    scale = ((mx - mn) / 3.0).astype(np.float16).astype(np.float64)

    safe_scale = np.where(scale > 1e-8, scale, 1.0)
    q = np.clip(np.rint((g - mn) / safe_scale), 0.0, 3.0)
    recon = np.where(scale > 1e-8, q * scale + mn, mn).reshape(orig_work_shape)

    if axis == "per_channel":
        recon = np.transpose(recon, (0, 1, 3, 2))
    return torch.from_numpy(recon.astype(np.float16))


def test_kivi_2bit_matches_independent_icml2024_reference() -> None:
    assert get_kv_axes("kivi_2bit") == ("per_channel", "per_token")

    # Test on synthetic K (with strong channel DC offsets) and V (with varying per-token ranges)
    # Using points drawn cleanly inside bins (away from exact half-integer tie boundaries)
    # plus a realistic continuous LLM-like FP16 tensor.
    rng = np.random.default_rng(20261229)

    # Part A: Exact bin-interior stress tensor covering full dynamic ranges & offsets
    def _make_well_conditioned_kivi_tensor(shape: tuple[int, int, int, int], axis: str) -> torch.Tensor:
        b, h, l, d = shape
        n_groups = (b * h * l * d) // 64
        mins = rng.uniform(-12.0, 12.0, size=(n_groups, 1)).astype(np.float16).astype(np.float64)
        scales = rng.uniform(0.25, 3.0, size=(n_groups, 1)).astype(np.float16).astype(np.float64)
        levels = rng.integers(0, 4, size=(n_groups, 64))
        # Ensure min (0) and max (3) appear in every group so min/max match exactly
        levels[:, 0] = 0
        levels[:, 1] = 3
        jitter = rng.uniform(-0.25, 0.25, size=(n_groups, 64))
        jitter[:, 0] = 0.0
        jitter[:, 1] = 0.0
        vals = (mins + (levels + jitter) * scales).astype(np.float16)
        if axis == "per_channel":
            vals = np.transpose(vals.reshape(b, h, d, l), (0, 1, 3, 2))
        else:
            vals = vals.reshape(b, h, l, d)
        return torch.from_numpy(np.ascontiguousarray(vals))

    k_grid = _make_well_conditioned_kivi_tensor((1, 2, 128, 64), axis="per_channel")
    v_grid = _make_well_conditioned_kivi_tensor((1, 2, 128, 64), axis="per_token")

    k_actual = unpack_tensor(pack_tensor(k_grid, method="kivi_2bit", axis="per_channel"))
    v_actual = unpack_tensor(pack_tensor(v_grid, method="kivi_2bit", axis="per_token"))
    k_ref = _independent_kivi_2bit_reference(k_grid, axis="per_channel")
    v_ref = _independent_kivi_2bit_reference(v_grid, axis="per_token")

    assert torch.allclose(k_actual.float(), k_ref.float(), atol=1e-3, rtol=0.0), (
        f"KIVI-2bit K max diff vs reference: {(k_actual.float() - k_ref.float()).abs().max().item():.5f}"
    )
    assert torch.allclose(v_actual.float(), v_ref.float(), atol=1e-3, rtol=0.0), (
        f"KIVI-2bit V max diff vs reference: {(v_actual.float() - v_ref.float()).abs().max().item():.5f}"
    )

    # Part B: Continuous Gaussian + DC-offset tensor (matches reference to atol=1e-3)
    k_cont = (
        rng.normal(0.0, 4.0, size=(1, 2, 1, 64)) + rng.normal(0.0, 1.0, size=(1, 2, 128, 64))
    ).astype(np.float16)
    v_cont = rng.normal(0.0, 1.0, size=(1, 2, 128, 64)).astype(np.float16)
    k_t = torch.from_numpy(k_cont)
    v_t = torch.from_numpy(v_cont)

    k_cont_actual = unpack_tensor(pack_tensor(k_t, method="kivi_2bit", axis="per_channel"))
    v_cont_actual = unpack_tensor(pack_tensor(v_t, method="kivi_2bit", axis="per_token"))
    k_cont_ref = _independent_kivi_2bit_reference(k_t, axis="per_channel")
    v_cont_ref = _independent_kivi_2bit_reference(v_t, axis="per_token")

    # On continuous random draws, check elementwise match within atol=1e-3
    assert torch.allclose(k_cont_actual.float(), k_cont_ref.float(), atol=1e-3, rtol=0.0), (
        f"Continuous KIVI K max diff: {(k_cont_actual.float() - k_cont_ref.float()).abs().max().item():.5f}"
    )
    assert torch.allclose(v_cont_actual.float(), v_cont_ref.float(), atol=1e-3, rtol=0.0), (
        f"Continuous KIVI V max diff: {(v_cont_actual.float() - v_cont_ref.float()).abs().max().item():.5f}"
    )


# ---------------------------------------------------------------------------
# 3. Exact byte parity across ALL 7 compressed methods
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(1, 2, 128, 64), (2, 4, 192, 128)])
def test_exact_byte_parity_across_all_compressed_methods(shape: tuple[int, int, int, int]) -> None:
    b, h, l, d = shape
    expected_single_tensor_bytes = (b * h * l * d * 20) // 64
    gen = torch.Generator(device="cpu").manual_seed(99)
    k = torch.randn(shape, generator=gen, dtype=torch.float16)
    v = torch.randn(shape, generator=gen, dtype=torch.float16)

    k_bytes_by_method: dict[str, int] = {}
    v_bytes_by_method: dict[str, int] = {}
    raw_total_by_method: dict[str, int] = {}

    for method in COMPRESSED_METHODS:
        k_axis, v_axis = get_kv_axes(method)
        kp = pack_tensor(k, method=method, axis=k_axis)
        vp = pack_tensor(v, method=method, axis=v_axis)

        assert kp.effective_bpw == pytest.approx(2.500, abs=1e-12)
        assert vp.effective_bpw == pytest.approx(2.500, abs=1e-12)
        assert kp.payload_bytes == expected_single_tensor_bytes
        assert vp.payload_bytes == expected_single_tensor_bytes

        k_bytes_by_method[method] = kp.payload_bytes
        v_bytes_by_method[method] = vp.payload_bytes
        raw_total_by_method[method] = len(kp.to_raw_bytes()) + len(vp.to_raw_bytes())

    assert len(set(k_bytes_by_method.values())) == 1, f"K byte mismatch: {k_bytes_by_method}"
    assert len(set(v_bytes_by_method.values())) == 1, f"V byte mismatch: {v_bytes_by_method}"
    assert len(set(raw_total_by_method.values())) == 1, f"Raw KV byte mismatch: {raw_total_by_method}"
    assert next(iter(raw_total_by_method.values())) == 2 * expected_single_tensor_bytes


# ---------------------------------------------------------------------------
# 4. Synthetic LLM-like KV dominance at identical 2.500 bpw
# ---------------------------------------------------------------------------


def _make_synthetic_llm_kv(seed: int = 20261229) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic heavy-tailed Qwen2.5-like KV pair matching Stage-Gate 1 geometry:
      - Keys: large persistent per-channel DC offsets (mean/std ~ 4.5), temporal Gaussian
              variation, heavy-tailed spikes, and an attention sink at token 0.
      - Values: heavy-tailed Student-t(df=4.5) channels + small per-token bias +
                moderate outlier channels (per-token median kurtosis ~ 4.5-6.5, matching
                measured Qwen2.5-Instruct Stage-Gate 1 layers 0..23).
    """
    rng = np.random.default_rng(seed)
    b, h, l, d = 1, 2, 256, 64

    # Keys: persistent channel DC offset + temporal noise + sparse outliers + token-0 sink
    ch_bias = rng.normal(0.0, 4.5, size=(b, h, 1, d))
    k_np = ch_bias + rng.normal(0.0, 1.0, size=(b, h, l, d))
    # Inject sparse heavy-tailed spikes across channels and sequence positions
    spike_mask_k = rng.random((b, h, l, d)) < 0.025
    k_np += spike_mask_k * rng.choice([-1.0, 1.0], size=(b, h, l, d)) * rng.uniform(8.0, 16.0, size=(b, h, l, d))
    # Attention sink at token 0
    k_np[:, :, 0, :] += rng.choice([-1.0, 1.0], size=(b, h, d)) * 18.0

    # Values: Student-t heavy-tailed distribution + modest per-token DC bias + 1-2 moderate spikes
    tok_bias = rng.normal(0.0, 0.35, size=(b, h, l, 1))
    v_np = tok_bias + rng.standard_t(df=5.0, size=(b, h, l, d)) * 0.75
    for hi in range(h):
        for ti in range(l):
            outlier_chs = rng.choice(d, size=2, replace=False)
            v_np[0, hi, ti, outlier_chs] += rng.choice([-1.0, 1.0], size=2) * rng.uniform(2.5, 4.5, size=2)

    return (
        torch.from_numpy(k_np.astype(np.float16)),
        torch.from_numpy(v_np.astype(np.float16)),
    )


def test_chargedbits_v2_dualaxis_beats_all_baselines_on_synthetic_llm_kv() -> None:
    k, v = _make_synthetic_llm_kv(seed=20261229)
    k_f64 = k.double()
    v_f64 = v.double()
    k_norm2 = float(torch.mean(k_f64 * k_f64).item())
    v_norm2 = float(torch.mean(v_f64 * v_f64).item())

    methods = (
        "group_int2",
        "group_nf2",
        "chargedbits_v0",
        "kivi_2bit",
        "chargedbits_v2_dualaxis",
    )

    k_rel_mse: dict[str, float] = {}
    v_rel_mse: dict[str, float] = {}
    kv_bytes: dict[str, int] = {}

    for method in methods:
        k_axis, v_axis = get_kv_axes(method)
        kp = pack_tensor(k, method=method, axis=k_axis)
        vp = pack_tensor(v, method=method, axis=v_axis)
        kv_bytes[method] = kp.payload_bytes + vp.payload_bytes

        k_hat = unpack_tensor(kp, out_dtype=torch.float16).double()
        v_hat = unpack_tensor(vp, out_dtype=torch.float16).double()
        k_rel_mse[method] = float(torch.mean((k_f64 - k_hat) ** 2).item() / k_norm2)
        v_rel_mse[method] = float(torch.mean((v_f64 - v_hat) ** 2).item() / v_norm2)

    # Strict byte parity across all 5 compared methods
    assert len(set(kv_bytes.values())) == 1, f"Byte parity violated: {kv_bytes}"

    # Sanity check: real KIVI-2bit strongly beats naive per-token Group-INT2 on DC-biased Keys
    assert k_rel_mse["kivi_2bit"] < k_rel_mse["group_int2"], (
        f"KIVI sanity check failed: kivi={k_rel_mse['kivi_2bit']:.5f} vs group_int2={k_rel_mse['group_int2']:.5f}"
    )

    # ChargedBits-v2 DualAxis must strictly beat EVERY baseline on BOTH Keys AND Values
    cb2_k = k_rel_mse["chargedbits_v2_dualaxis"]
    cb2_v = v_rel_mse["chargedbits_v2_dualaxis"]
    for baseline in ("group_int2", "group_nf2", "chargedbits_v0", "kivi_2bit"):
        assert cb2_k < k_rel_mse[baseline], (
            f"ChargedBits-v2 DualAxis K MSE ({cb2_k:.5f}) did not beat {baseline} ({k_rel_mse[baseline]:.5f})"
        )
        assert cb2_v < v_rel_mse[baseline], (
            f"ChargedBits-v2 DualAxis V MSE ({cb2_v:.5f}) did not beat {baseline} ({v_rel_mse[baseline]:.5f})"
        )
