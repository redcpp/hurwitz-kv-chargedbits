"""Formal mathematical verification & Hypothesis property suite for primitives (T1-T6).

Verifies unconditional Level-1 algebraic & statistical invariants:
  - T1: Strict bijectivity of 4-bit reversible gate LUT_4BIT (S_16) and nibble-wise
        byte gate LUT_8BIT = LUT_4BIT (x) LUT_4BIT (S_256).
  - T2: Exact Shannon entropy conservation |Delta H| < 1e-12 bits across arbitrary
        probability simplices under both LUT_4BIT and LUT_8BIT.
  - T3: Coprime permutation `move_q` bijectivity & 4-channel outlier burst separation
        into 4 distinct pairs across dims in {64, 128, 256}.
  - T4: Exact orthogonality ||M^T M - I_64||_inf < 1e-12 for Hadamard and Hurwitz
        mixing matrices, maximal incoherence, and exact L2 norm preservation.
  - T5: HasKurtosisBound invariance on heavy-tailed 64-element blocks with 1-3 extreme
        outliers (10x-40x spikes, raw kurtosis > 15 -> post-mixing median kurtosis < 3.5).
  - T6: Pure Hurwitz-256 lattice shell invariants (24+24+96+16+96 = 256 unique points)
        and Hurwitz-4D VQ codebook deterministic SHA-256 integrity + N(0, I_4) MSE < 0.100
        (strictly better than optimal 1D Lloyd-Max 0.11794).
"""

from __future__ import annotations

import hashlib
import itertools
import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from qwen_kv_chargedbits import primitives
from qwen_kv_chargedbits.primitives import (
    INV_LUT_4BIT,
    INV_LUT_8BIT,
    LLOYD_MAX_1D_2BIT,
    LUT_4BIT,
    LUT_8BIT,
    build_balanced_signs,
    build_coprime_permutation,
    build_hadamard_matrix,
    build_hurwitz_orthogonal_64,
    build_mixing_matrix,
    enumerate_hurwitz_256_pure,
    get_hurwitz_4d_vq_codebook,
    verify_shannon_entropy_conservation,
)


# ---------------------------------------------------------------------------
# Helpers & Hypothesis Strategies
# ---------------------------------------------------------------------------


def _shannon_entropy_bits(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    mask = p > 0.0
    return -float(np.sum(p[mask] * np.log2(p[mask])))


def _pearson_kurtosis(blocks: np.ndarray) -> np.ndarray:
    """Compute raw (non-excess) Pearson kurtosis along the last axis (Gaussian == 3.0)."""
    x = np.asarray(blocks, dtype=np.float64)
    centered = x - np.mean(x, axis=-1, keepdims=True)
    m2 = np.mean(centered * centered, axis=-1)
    m4 = np.mean((centered * centered) ** 2, axis=-1)
    return m4 / np.maximum(m2 * m2, 1e-24)


@st.composite
def probability_simplex(draw: st.DrawFn, dim: int) -> np.ndarray:
    """Draw arbitrary probability distributions on the (dim-1)-simplex.

    Covers dense random weights, sparse distributions with exact zeros,
    degenerate point masses, and near-uniform distributions.
    """
    mode = draw(st.sampled_from(["dense", "sparse", "point_mass", "skewed"]))
    if mode == "point_mass":
        idx = draw(st.integers(min_value=0, max_value=dim - 1))
        probs = np.zeros(dim, dtype=np.float64)
        probs[idx] = 1.0
        return probs

    if mode == "sparse":
        k = draw(st.integers(min_value=2, max_value=min(dim, 8)))
        indices = draw(
            st.lists(
                st.integers(min_value=0, max_value=dim - 1),
                min_size=k,
                max_size=k,
                unique=True,
            )
        )
        raw_w = draw(
            st.lists(
                st.floats(min_value=1e-6, max_value=1e4, allow_nan=False, allow_infinity=False),
                min_size=k,
                max_size=k,
            )
        )
        probs = np.zeros(dim, dtype=np.float64)
        w = np.asarray(raw_w, dtype=np.float64)
        probs[indices] = w / np.sum(w)
        return probs

    if mode == "skewed":
        log_w = draw(
            arrays(
                np.float64,
                shape=(dim,),
                elements=st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
            )
        )
        log_w = log_w - np.max(log_w)
        w = np.exp(log_w)
        return w / np.sum(w)

    # Dense non-negative weights
    weights = draw(
        arrays(
            np.float64,
            shape=(dim,),
            elements=st.floats(min_value=0.0, max_value=1e5, allow_nan=False, allow_infinity=False),
        ).filter(lambda arr: float(np.sum(arr)) > 1e-12)
    )
    return weights / float(np.sum(weights))


# ---------------------------------------------------------------------------
# T1: Strict bijectivity of 4-bit (S_16) and nibble-wise 8-bit (S_256) gates
# ---------------------------------------------------------------------------


def test_t1_lut_4bit_strict_bijectivity() -> None:
    assert isinstance(LUT_4BIT, np.ndarray)
    assert isinstance(INV_LUT_4BIT, np.ndarray)
    assert LUT_4BIT.shape == (16,)
    assert INV_LUT_4BIT.shape == (16,)
    assert LUT_4BIT.dtype == np.uint8
    assert INV_LUT_4BIT.dtype == np.uint8

    domain = np.arange(16, dtype=np.uint8)
    assert set(LUT_4BIT.tolist()) == set(range(16)), "LUT_4BIT must be surjective on {0..15}"
    assert set(INV_LUT_4BIT.tolist()) == set(range(16)), "INV_LUT_4BIT must be surjective on {0..15}"

    # Exact bilateral inverse across all 16 elements
    assert np.array_equal(INV_LUT_4BIT[LUT_4BIT], domain)
    assert np.array_equal(LUT_4BIT[INV_LUT_4BIT], domain)

    # Non-trivial reversible Toffoli/CNOT bijection (not identity)
    assert not np.array_equal(LUT_4BIT, domain)


def test_t1_lut_8bit_nibble_tensor_product_bijectivity() -> None:
    assert isinstance(LUT_8BIT, np.ndarray)
    assert isinstance(INV_LUT_8BIT, np.ndarray)
    assert LUT_8BIT.shape == (256,)
    assert INV_LUT_8BIT.shape == (256,)
    assert LUT_8BIT.dtype == np.uint8
    assert INV_LUT_8BIT.dtype == np.uint8

    domain = np.arange(256, dtype=np.uint8)
    assert set(LUT_8BIT.tolist()) == set(range(256)), "LUT_8BIT must be surjective on {0..255}"
    assert set(INV_LUT_8BIT.tolist()) == set(range(256)), "INV_LUT_8BIT must be surjective on {0..255}"

    # Exact bilateral inverse across all 256 elements
    assert np.array_equal(INV_LUT_8BIT[LUT_8BIT], domain)
    assert np.array_equal(LUT_8BIT[INV_LUT_8BIT], domain)

    # Exact nibble-wise tensor product homomorphism: Gamma = gamma (x) gamma
    for byte_val in range(256):
        hi = (byte_val >> 4) & 0x0F
        lo = byte_val & 0x0F
        expected_fwd = (int(LUT_4BIT[hi]) << 4) | int(LUT_4BIT[lo])
        expected_inv = (int(INV_LUT_4BIT[hi]) << 4) | int(INV_LUT_4BIT[lo])
        assert int(LUT_8BIT[byte_val]) == expected_fwd
        assert int(INV_LUT_8BIT[byte_val]) == expected_inv


# ---------------------------------------------------------------------------
# T2: Exact Shannon entropy conservation (|Delta H| < 1e-12 bits)
# ---------------------------------------------------------------------------


@given(probs=probability_simplex(16))
@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_t2_shannon_entropy_conservation_4bit_hypothesis(probs: np.ndarray) -> None:
    delta_fwd = verify_shannon_entropy_conservation(probs, LUT_4BIT)
    delta_inv = verify_shannon_entropy_conservation(probs, INV_LUT_4BIT)
    assert delta_fwd < 1e-12
    assert delta_inv < 1e-12

    # Independent pushforward cross-check
    pushed = np.zeros_like(probs)
    np.add.at(pushed, LUT_4BIT, probs)
    assert abs(_shannon_entropy_bits(probs) - _shannon_entropy_bits(pushed)) < 1e-12


@given(probs=probability_simplex(256))
@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_t2_shannon_entropy_conservation_8bit_hypothesis(probs: np.ndarray) -> None:
    delta_fwd = verify_shannon_entropy_conservation(probs, LUT_8BIT)
    delta_inv = verify_shannon_entropy_conservation(probs, INV_LUT_8BIT)
    assert delta_fwd < 1e-12
    assert delta_inv < 1e-12

    # Independent pushforward cross-check
    pushed = np.zeros_like(probs)
    np.add.at(pushed, LUT_8BIT, probs)
    assert abs(_shannon_entropy_bits(probs) - _shannon_entropy_bits(pushed)) < 1e-12


def test_t2_shannon_entropy_boundaries_and_nonbijective_negative_control() -> None:
    # Exact uniform distributions: H = 4.0 bits and H = 8.0 bits
    u16 = np.full(16, 1.0 / 16.0, dtype=np.float64)
    u256 = np.full(256, 1.0 / 256.0, dtype=np.float64)
    assert verify_shannon_entropy_conservation(u16, LUT_4BIT) < 1e-12
    assert verify_shannon_entropy_conservation(u256, LUT_8BIT) < 1e-12

    # Negative control: a colliding (non-bijective) map MUST violate entropy conservation
    colliding_lut = LUT_4BIT.copy()
    colliding_lut[1] = colliding_lut[0]
    assert verify_shannon_entropy_conservation(u16, colliding_lut) > 0.1


# ---------------------------------------------------------------------------
# T3: Coprime permutation `move_q` bijectivity & 4-channel burst separation
# ---------------------------------------------------------------------------


@given(dim=st.sampled_from([64, 128, 256]), data=st.data())
@settings(max_examples=120, deadline=None)
def test_t3_move_q_bijectivity_and_burst_separation_hypothesis(dim: int, data: st.DataObject) -> None:
    burst_start = data.draw(st.integers(min_value=0, max_value=dim - 1))
    perm, inv_perm = build_coprime_permutation(dim)

    assert perm.shape == (dim,)
    assert inv_perm.shape == (dim,)
    assert len(set(perm.tolist())) == dim
    assert np.array_equal(inv_perm[perm], np.arange(dim, dtype=np.int64))
    assert np.array_equal(perm[inv_perm], np.arange(dim, dtype=np.int64))

    burst = [(burst_start + k) % dim for k in range(4)]

    # Both scatter (pos = perm[c]) and gather (pos = inv_perm[c]) must place the
    # 4 contiguous outlier channels into 4 strictly distinct 2-channel pairs.
    scatter_pairs = {int(perm[c]) // 2 for c in burst}
    gather_pairs = {int(inv_perm[c]) // 2 for c in burst}
    assert len(scatter_pairs) == 4
    assert len(gather_pairs) == 4

    # Verify on an explicit outlier vector: at most 1 spike per 2-element pair
    vec = np.zeros(dim, dtype=np.float64)
    vec[burst] = np.array([100.0, -95.0, 90.0, -85.0])
    assert int(np.max(np.sum(vec[perm].reshape(-1, 2) != 0.0, axis=1))) == 1
    assert int(np.max(np.sum(vec[inv_perm].reshape(-1, 2) != 0.0, axis=1))) == 1


@pytest.mark.parametrize("dim", [64, 128, 256])
def test_t3_move_q_exhaustive_all_burst_positions(dim: int) -> None:
    """Exhaustive verification over every possible 4-channel burst start in [0, dim)."""
    perm, inv_perm = build_coprime_permutation(dim)
    for start in range(dim):
        burst = [(start + k) % dim for k in range(4)]
        assert len({int(perm[c]) // 2 for c in burst}) == 4
        assert len({int(inv_perm[c]) // 2 for c in burst}) == 4


# ---------------------------------------------------------------------------
# T4: Exact orthogonality & zero-parameter L2 norm preservation
# ---------------------------------------------------------------------------


def test_t4_balanced_signs_and_orthogonal_matrices_exactness() -> None:
    signs = build_balanced_signs(64)
    assert signs.shape == (64,)
    assert signs.dtype == np.float64
    assert set(signs.tolist()) == {-1.0, 1.0}
    assert abs(float(np.sum(signs))) == 0.0, "64-dim balanced signs must have exact zero sum"

    eye64 = np.eye(64, dtype=np.float64)
    matrices = {
        "hadamard_raw": build_hadamard_matrix(64),
        "hurwitz_raw": build_hurwitz_orthogonal_64(),
        "hadamard_mixing": build_mixing_matrix(64, kind="hadamard"),
        "hurwitz_mixing": build_mixing_matrix(64, kind="hurwitz"),
    }

    for name, mat in matrices.items():
        assert mat.shape == (64, 64), f"{name}: wrong shape"
        assert mat.dtype == np.float64, f"{name}: expected float64"
        err_left = mat.T @ mat - eye64
        err_right = mat @ mat.T - eye64
        assert float(np.max(np.abs(err_left))) < 1e-12, f"{name}: M^T M != I (max abs)"
        assert float(np.linalg.norm(err_left, ord=np.inf)) < 1e-12, f"{name}: ||M^T M - I||_inf >= 1e-12"
        assert float(np.max(np.abs(err_right))) < 1e-12, f"{name}: M M^T != I (max abs)"
        assert float(np.linalg.norm(err_right, ord=np.inf)) < 1e-12, f"{name}: ||M M^T - I||_inf >= 1e-12"
        # Maximal incoherence: every entry has exact magnitude 1/sqrt(64) = 1/8
        assert np.allclose(np.abs(mat), 1.0 / 8.0, atol=1e-12), f"{name}: not maximally incoherent"
        # Full orthogonal singular spectrum: every singular value equals 1.0 exactly
        singular_values = np.linalg.svd(mat, compute_uv=False)
        assert np.allclose(singular_values, 1.0, atol=1e-12), f"{name}: singular values != 1.0"


@given(
    kind=st.sampled_from(["hadamard", "hurwitz"]),
    x=arrays(
        np.float64,
        shape=(64,),
        elements=st.floats(min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False),
    ),
    y=arrays(
        np.float64,
        shape=(64,),
        elements=st.floats(min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False),
    ),
)
@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_t4_norm_and_inner_product_preservation_hypothesis(
    kind: str,
    x: np.ndarray,
    y: np.ndarray,
) -> None:
    mat = build_mixing_matrix(64, kind=kind)
    mx = mat @ x
    my = mat @ y

    norm_x = float(np.linalg.norm(x))
    norm_mx = float(np.linalg.norm(mx))
    assert norm_mx == pytest.approx(norm_x, rel=1e-12, abs=1e-12)

    # Row-vector convention x @ M^T also preserves L2 norm identically
    assert float(np.linalg.norm(x @ mat.T)) == pytest.approx(norm_x, rel=1e-12, abs=1e-12)

    # Exact orthogonal roundtrip M^T (M x) == x
    scale = max(1.0, norm_x)
    assert float(np.max(np.abs(mat.T @ mx - x))) < 1e-11 * scale

    # Inner-product invariance <Mx, My> == <x, y>
    ip_scale = max(1.0, norm_x * float(np.linalg.norm(y)))
    assert abs(float(np.dot(mx, my)) - float(np.dot(x, y))) < 1e-11 * ip_scale


# ---------------------------------------------------------------------------
# T5: HasKurtosisBound invariance under orthogonal mixing M_64
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["hadamard", "hurwitz"])
@pytest.mark.parametrize("n_spikes", [1, 2, 3])
def test_t5_has_kurtosis_bound_heavy_tailed_blocks(kind: str, n_spikes: int) -> None:
    rng = np.random.default_rng(202600 + n_spikes)
    n_blocks = 256
    blocks = rng.standard_normal((n_blocks, 64))

    # Inject 1-3 extreme outliers (10x-40x spikes; for 3 simultaneous spikes use 18x-40x
    # so raw heavy-tailed kurtosis strictly exceeds 15 across blocks).
    min_amp = 10.0 if n_spikes < 3 else 18.0
    for i in range(n_blocks):
        pos = rng.choice(64, size=n_spikes, replace=False)
        amps = rng.uniform(min_amp, 40.0, size=n_spikes)
        signs = rng.choice([-1.0, 1.0], size=n_spikes)
        blocks[i, pos] += signs * amps

    raw_median_kurt = float(np.median(_pearson_kurtosis(blocks)))
    assert raw_median_kurt > 15.0, f"Precondition failed: raw kurtosis={raw_median_kurt:.2f} <= 15"

    mat = build_mixing_matrix(64, kind=kind)
    centered = blocks - np.mean(blocks, axis=1, keepdims=True)
    mixed = centered @ mat.T
    mixed_median_kurt = float(np.median(_pearson_kurtosis(mixed)))
    assert mixed_median_kurt < 3.5, (
        f"HasKurtosisBound violated for {kind} ({n_spikes} spikes): "
        f"raw={raw_median_kurt:.2f}, mixed={mixed_median_kurt:.2f} >= 3.5"
    )


@given(
    kind=st.sampled_from(["hadamard", "hurwitz"]),
    n_spikes=st.integers(min_value=1, max_value=3),
    spike_amp=st.floats(min_value=20.0, max_value=40.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_t5_has_kurtosis_bound_hypothesis(
    kind: str,
    n_spikes: int,
    spike_amp: float,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    n_blocks = 64
    blocks = rng.standard_normal((n_blocks, 64))
    for i in range(n_blocks):
        # Mix both random and contiguous outlier bursts
        if i % 2 == 0:
            start = int(rng.integers(0, 64))
            pos = [(start + k) % 64 for k in range(n_spikes)]
        else:
            pos = rng.choice(64, size=n_spikes, replace=False)
        signs = rng.choice([-1.0, 1.0], size=n_spikes)
        blocks[i, pos] += signs * spike_amp

    raw_median = float(np.median(_pearson_kurtosis(blocks)))
    assert raw_median > 15.0

    mat = build_mixing_matrix(64, kind=kind)
    mixed = (blocks - np.mean(blocks, axis=1, keepdims=True)) @ mat.T
    mixed_median = float(np.median(_pearson_kurtosis(mixed)))
    assert mixed_median < 3.5


# ---------------------------------------------------------------------------
# T6: Pure Hurwitz-256 lattice shell invariants & Hurwitz-4D VQ SHA-256 + MSE
# ---------------------------------------------------------------------------


def test_t6_pure_hurwitz_256_lattice_invariants() -> None:
    cb = enumerate_hurwitz_256_pure()
    assert cb.shape == (256, 4)
    assert cb.dtype == np.float64
    assert np.all(np.isfinite(cb))

    # Exact 256 unique points, zero duplicates
    unique_pts = np.unique(np.round(cb, 10), axis=0)
    assert unique_pts.shape == (256, 4), f"Expected 256 unique points, got {unique_pts.shape[0]}"

    # Strictly positive minimum separation between distinct lattice points
    diffs = cb[:, None, :] - cb[None, :, :]
    dist2 = np.sum(diffs * diffs, axis=-1)
    np.fill_diagonal(dist2, np.inf)
    assert float(np.min(dist2)) > 1e-4

    # Exact Hurwitz shell count structure: 24 + 24 + 96 + 16 + 96 = 256
    norms2 = np.sum(cb * cb, axis=1)
    min_n2 = float(np.min(norms2))
    assert min_n2 > 0.0
    rel_norms2 = norms2 / min_n2
    rounded_shells = np.rint(rel_norms2).astype(int)
    assert float(np.max(np.abs(rel_norms2 - rounded_shells))) < 1e-9, (
        "Pure Hurwitz-256 squared norms must be exact integer multiples of the unit shell"
    )
    shell_ids, shell_counts = np.unique(rounded_shells, return_counts=True)
    assert dict(zip(shell_ids.tolist(), shell_counts.tolist())) == {
        1: 24,
        2: 24,
        3: 96,
        4: 16,
        5: 96,
    }

    # Exact Hurwitz quaternion ring membership H = Z^4 U (Z + 1/2)^4 upon rescaling by 1/alpha
    alpha = math.sqrt(min_n2)
    unscaled = cb / alpha
    for row in unscaled:
        is_int_coset = bool(np.all(np.abs(row - np.rint(row)) < 1e-9))
        is_half_coset = bool(np.all(np.abs(row - (np.floor(row) + 0.5)) < 1e-9))
        assert is_int_coset or is_half_coset, f"Point {row} not in Hurwitz ring H"

    # Shell 4 must be the exact 16 hypercube corners (+-1, +-1, +-1, +-1)
    shell4_pts = unscaled[rounded_shells == 4]
    expected_corners = np.array(list(itertools.product([-1.0, 1.0], repeat=4)), dtype=np.float64)
    assert np.array_equal(
        np.sort(np.round(shell4_pts).astype(int).view([("", int)] * 4), axis=0),
        np.sort(expected_corners.astype(int).view([("", int)] * 4), axis=0),
    )

    # Central symmetry (closed under negation q -> -q)
    assert np.allclose(np.mean(cb, axis=0), 0.0, atol=1e-12)


def test_t6_hurwitz_4d_vq_codebook_sha256_integrity_and_mse_bound(tmp_path: Path) -> None:
    cb1 = get_hurwitz_4d_vq_codebook()
    cb2 = get_hurwitz_4d_vq_codebook()

    assert cb1.shape == (256, 4)
    assert cb1.dtype == np.float64
    assert np.all(np.isfinite(cb1))
    assert np.unique(np.round(cb1, 10), axis=0).shape == (256, 4)

    # Deterministic bit-for-bit identical reads & SHA-256 integrity
    h1 = hashlib.sha256(np.ascontiguousarray(cb1).tobytes()).hexdigest()
    h2 = hashlib.sha256(np.ascontiguousarray(cb2).tobytes()).hexdigest()
    assert h1 == h2
    assert np.array_equal(cb1, cb2)

    # Verify artifact SHA-256 constant is populated and matches on-disk artifact
    if hasattr(primitives, "CODEBOOK_HURWITZ4D_SHA256") and hasattr(
        primitives, "CODEBOOK_HURWITZ4D_PATH"
    ):
        expected_hex = primitives.CODEBOOK_HURWITZ4D_SHA256
        assert isinstance(expected_hex, str) and len(expected_hex) == 64
        int(expected_hex, 16)  # valid hexadecimal SHA-256 digest
        raw_bytes = primitives.CODEBOOK_HURWITZ4D_PATH.read_bytes()
        assert hashlib.sha256(raw_bytes).hexdigest() == expected_hex

        # Negative control: single-bit tamper MUST raise ValueError when verify_codebook_sha256 exists
        if hasattr(primitives, "verify_codebook_sha256"):
            tampered_path = tmp_path / "tampered_codebook.npy"
            tampered = bytearray(raw_bytes)
            tampered[-1] ^= 0x01
            tampered_path.write_bytes(bytes(tampered))
            with pytest.raises(ValueError, match="SHA-256"):
                primitives.verify_codebook_sha256(tampered_path, expected_hex)

    # Theoretical isotropic N(0, I_4) MSE strictly beats 1D Lloyd-Max (0.11794) and is < 0.100
    rng = np.random.default_rng(20261229)
    half_draws = rng.standard_normal((60_000, 4))
    samples = np.vstack([half_draws, -half_draws])  # 120,000 antipodally balanced N(0, I_4) draws

    def _per_coord_mse_4d(codebook: np.ndarray) -> float:
        cb_t = codebook.T
        cb_n2 = np.sum(codebook * codebook, axis=1, keepdims=True).T
        total = 0.0
        for start in range(0, len(samples), 30_000):
            x = samples[start : start + 30_000]
            x_n2 = np.sum(x * x, axis=1)
            min_adj = np.min(cb_n2 - 2.0 * (x @ cb_t), axis=1)
            total += float(np.sum(np.maximum(0.0, x_n2 + min_adj)))
        return total / (len(samples) * 4.0)

    # 1D Lloyd-Max sanity baseline on the same samples
    flat = samples.reshape(-1)
    mse_1d = float(np.mean(np.min((flat[:, None] - LLOYD_MAX_1D_2BIT[None, :]) ** 2, axis=1)))
    mse_pure = _per_coord_mse_4d(enumerate_hurwitz_256_pure())
    mse_vq = _per_coord_mse_4d(cb1)

    assert abs(mse_1d - 0.11794) < 0.0025
    assert mse_pure < 0.11794, f"Pure Hurwitz-256 MSE {mse_pure:.5f} did not beat 1D Lloyd-Max"
    assert mse_vq < 0.100, f"Hurwitz-4D VQ MSE {mse_vq:.5f} must be strictly < 0.100"
    assert mse_vq < mse_pure, f"Hurwitz-4D VQ ({mse_vq:.5f}) should beat pure Hurwitz ({mse_pure:.5f})"
