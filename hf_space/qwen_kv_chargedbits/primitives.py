"""Pure mathematical primitives for ChargedBits-v2 (Hurwitz-4D orthogonal lattice quantizer).

All constructions here are unconditional (Level-1 constructive scaffolding):
  - Exact reversible 4-bit Toffoli/CNOT bijection γ ∈ S_16 (ht(graph γ) = 0) and
    nibble-wise 8-bit bijection Γ = γ ⊗ γ ∈ S_256 with exact Shannon entropy conservation.
  - Coprime wire permutation `move_q` (gcd(stride, dim) = 1).
  - Deterministic zero-sum splitmix64 Rademacher sign vectors in {-1, +1}^dim.
  - Normalized Walsh-Hadamard H_n and Hurwitz quaternionic L(q_H)^{⊗3} orthogonal transforms.
  - Exact 256 closed Hurwitz integer quaternion orbits H = Z^4 U (Z + 1/2)^4.
  - Deterministic 4D Gaussian VQ codebook seeded from the 256 Hurwitz orbits and refined
    exclusively on synthetic isotropic N(0, I_4) (ZERO LLM data), verified via SHA-256.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import math
from pathlib import Path

import numpy as np

# True optimal 4-level Lloyd-Max centroids for standard normal N(0, 1).
# Decision thresholds: [-0.98159883, 0.0, +0.98159883]; theoretical MSE ≈ 0.11748.
LLOYD_MAX_1D_2BIT: np.ndarray = np.array(
    [-1.51041761, -0.45278003, 0.45278003, 1.51041761],
    dtype=np.float64,
)

# Exact optimal uniform scalar α* minimizing E_{X~N(0,I_4)}[min_{h in H_256} ||X - α h||^2]
# for the 256 closed Hurwitz quaternion orbits (computed via fixed-point iteration on 1M N(0,I_4) draws).
PURE_HURWITZ_256_ALPHA: float = 1.1422382165

CODEBOOK_HURWITZ4D_PATH: Path = Path(__file__).resolve().parent / "codebook_hurwitz4d.npy"
CODEBOOK_HURWITZ4D_SHA256: str = (
    "374781e338393423f6ff5f398449dda7538680ad0f1b1c453b9eddd0032bb1c2"
)


def build_reversible_4bit_gate() -> tuple[np.ndarray, np.ndarray]:
    """Construct the exact reversible 4-bit Toffoli/CNOT bijection γ : {0..15} -> {0..15}.

    Graph height ht(graph γ) = 0; exact bijection with inverse γ⁻¹.
    """
    lut = np.zeros(16, dtype=np.uint8)
    for w in range(16):
        b0 = (w >> 0) & 1
        b1 = (w >> 1) & 1
        b2 = (w >> 2) & 1
        b3 = (w >> 3) & 1
        b1 ^= b0 & b2            # Toffoli(b0, b2 -> b1)
        b3 ^= b1 & (~b2 & 1)     # Negated-control Toffoli
        b0 ^= b3                 # CNOT(b3 -> b0)
        b2 ^= b0 & b1            # Toffoli(b0, b1 -> b2)
        lut[w] = np.uint8((b3 << 3) | (b2 << 2) | (b1 << 1) | b0)

    inv_lut = np.zeros(16, dtype=np.uint8)
    for idx, code in enumerate(lut):
        inv_lut[int(code)] = np.uint8(idx)
    return lut, inv_lut


def build_reversible_8bit_gate(
    lut_4bit: np.ndarray,
    inv_lut_4bit: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct the byte-level nibble-wise reversible bijection Γ = γ ⊗ γ ∈ S_256."""
    lut = np.zeros(256, dtype=np.uint8)
    inv_lut = np.zeros(256, dtype=np.uint8)
    for b in range(256):
        hi = (b >> 4) & 0x0F
        lo = b & 0x0F
        lut[b] = np.uint8((int(lut_4bit[hi]) << 4) | int(lut_4bit[lo]))
        inv_lut[b] = np.uint8((int(inv_lut_4bit[hi]) << 4) | int(inv_lut_4bit[lo]))
    return lut, inv_lut


LUT_4BIT, INV_LUT_4BIT = build_reversible_4bit_gate()
LUT_8BIT, INV_LUT_8BIT = build_reversible_8bit_gate(LUT_4BIT, INV_LUT_4BIT)


def build_coprime_permutation(
    dim: int,
    stride: int = 37,
    offset: int = 13,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic coprime wire permutation `move_q` dispersing contiguous channels.

    Returns `(perm, inv_perm)` of dtype `int64` such that `perm[inv_perm] == arange(dim)`.
    """
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if dim == 1:
        z = np.zeros(1, dtype=np.int64)
        return z, z.copy()

    s = stride
    if math.gcd(s, dim) != 1:
        s = max(1, stride)
        while math.gcd(s, dim) != 1:
            s += 1
    perm = np.array([(s * i + offset) % dim for i in range(dim)], dtype=np.int64)
    inv_perm = np.argsort(perm).astype(np.int64)
    return perm, inv_perm


def _splitmix64(value: int) -> int:
    """Deterministic 64-bit SplitMix64 mixing step."""
    x = (value * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def build_balanced_signs(dim: int = 64) -> np.ndarray:
    """Deterministic SplitMix64 Rademacher signs in {-1.0, +1.0} with exact balanced count.

    For every even `dim` (including `dim = 64`), assigns exactly `dim // 2` entries to `+1.0`
    and `dim // 2` entries to `-1.0` (exact zero sum), ordered by SplitMix64 hashes so there
    is zero periodic resonance with RoPE sinusoids.
    """
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    hashes = np.array([_splitmix64(i + 1) for i in range(dim)], dtype=np.uint64)
    order = np.argsort(hashes, kind="stable")
    signs = np.full(dim, -1.0, dtype=np.float64)
    signs[order[: dim // 2]] = 1.0
    if dim % 2 == 1:
        signs[order[dim // 2]] = 1.0 if (int(hashes[order[dim // 2]]) & 1) == 0 else -1.0
    return signs


def build_hadamard_matrix(n: int = 64) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard matrix H_n (exact orthogonal H^T H = I)."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard dimension n must be a power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    steps = n.bit_length() - 1
    for _ in range(steps):
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def build_hurwitz_orthogonal_64() -> np.ndarray:
    """Exact 64x64 orthogonal matrix L(q_H)^{⊗3} from Hurwitz unit quaternion q_H = (1+i+j+k)/2.

    Every entry has magnitude 1/8 (maximal incoherence) and Q^T Q = I_64 to machine precision.
    """
    q4 = 0.5 * np.array(
        [
            [1.0, -1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0, -1.0],
            [1.0, -1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    q16 = np.kron(q4, q4)
    return np.kron(q16, q4)


def build_mixing_matrix(dim: int = 64, kind: str = "hadamard") -> np.ndarray:
    """Build exact orthogonal incoherent mixing matrix M = Q @ diag(s) @ P_{move_q}.

    Satisfies M^T M = M M^T = I_dim with zero stored per-block parameters.
    """
    if kind == "hadamard":
        q_mat = build_hadamard_matrix(dim)
    elif kind == "hurwitz":
        if dim == 64:
            q_mat = build_hurwitz_orthogonal_64()
        else:
            # Support general powers of 4 cleanly via Kronecker powers of L(q_H)
            if dim < 4 or (dim & (dim - 1)) != 0 or ((dim.bit_length() - 1) % 2 != 0):
                raise ValueError(f"Hurwitz orthogonal matrix requires dim = 4^k, got {dim}")
            q4 = 0.5 * np.array(
                [
                    [1.0, -1.0, -1.0, -1.0],
                    [1.0, 1.0, -1.0, 1.0],
                    [1.0, 1.0, 1.0, -1.0],
                    [1.0, -1.0, 1.0, 1.0],
                ],
                dtype=np.float64,
            )
            q_mat = q4.copy()
            k = (dim.bit_length() - 1) // 2
            for _ in range(k - 1):
                q_mat = np.kron(q_mat, q4)
    else:
        raise ValueError(f"Unknown mixing matrix kind: {kind!r}. Expected 'hadamard' or 'hurwitz'.")

    perm, _ = build_coprime_permutation(dim)
    signs = build_balanced_signs(dim)
    p_mat = np.eye(dim, dtype=np.float64)[perm]
    return q_mat @ (signs[:, None] * p_mat)


def enumerate_hurwitz_shells(max_norm2: int = 6) -> dict[int, np.ndarray]:
    """Enumerate exact Hurwitz integer quaternions H = Z^4 U (Z + 1/2)^4 grouped by squared norm."""
    bound = int(math.ceil(math.sqrt(max_norm2)))
    shells: dict[int, list[tuple[float, float, float, float]]] = {}

    # Integer coset Z^4
    int_vals = range(-bound, bound + 1)
    for coords in itertools.product(int_vals, repeat=4):
        n2 = sum(c * c for c in coords)
        if 0 <= n2 <= max_norm2:
            shells.setdefault(n2, []).append(tuple(float(c) for c in coords))

    # Half-integer coset (Z + 1/2)^4
    half_vals = [i + 0.5 for i in range(-bound, bound)]
    for coords in itertools.product(half_vals, repeat=4):
        n2 = int(round(sum(c * c for c in coords)))
        if 0 <= n2 <= max_norm2:
            shells.setdefault(n2, []).append(coords)

    return {k: np.array(v, dtype=np.float64) for k, v in sorted(shells.items())}


def _enumerate_hurwitz_256_unscaled() -> np.ndarray:
    """Return the exact unscaled 256 closed Hurwitz quaternion orbits in H = Z^4 U (Z + 1/2)^4:
      - 24 norm^2 = 1 Hurwitz units (8 integer + 16 half-integer)
      - 24 norm^2 = 2 integer lattice points
      - 96 norm^2 = 3 points (32 integer + 64 half-integer)
      - 16 norm^2 = 4 corners (±1, ±1, ±1, ±1)
      - 96 norm^2 = 5 half-integer permutations of (±3/2, ±3/2, ±1/2, ±1/2)
    Total: 24 + 24 + 96 + 16 + 96 = 256 points (strictly closed under signed permutations).
    """
    shells = enumerate_hurwitz_shells(max_norm2=5)
    s1 = shells[1]  # 24
    s2 = shells[2]  # 24
    s3 = shells[3]  # 96
    s4_corners = np.array(list(itertools.product([-1.0, 1.0], repeat=4)), dtype=np.float64)  # 16
    s5_half = shells[5][np.all(np.abs(shells[5] % 1.0) == 0.5, axis=1)]  # 96

    pts = np.vstack([s1, s2, s3, s4_corners, s5_half])
    if pts.shape != (256, 4):
        raise RuntimeError(f"Expected 256 Hurwitz orbit points, got {pts.shape}")
    return pts


def enumerate_hurwitz_256_pure() -> np.ndarray:
    """Return the 256 closed Hurwitz quaternion orbits optimally scaled for isotropic N(0, I_4)."""
    return _enumerate_hurwitz_256_unscaled() * PURE_HURWITZ_256_ALPHA


def _compute_optimal_pure_hurwitz_alpha(
    seed: int = 20261229,
    num_samples: int = 1_000_000,
    iters: int = 15,
) -> tuple[float, float]:
    """Fixed-point solver for exact optimal scalar α* on isotropic N(0, I_4) (zero LLM data)."""
    pts = _enumerate_hurwitz_256_unscaled()
    pts_t = pts.T
    pts_norm2 = np.sum(pts * pts, axis=1, keepdims=True).T  # (1, 256)

    rng = np.random.default_rng(seed)
    half = num_samples // 2
    h_draws = rng.standard_normal((half, 4))
    samples = np.vstack([h_draws, -h_draws])

    alpha = 0.99
    chunk = 100_000
    for _ in range(iters):
        num = 0.0
        den = 0.0
        a2_n2 = (alpha * alpha) * pts_norm2
        two_a_pt = (2.0 * alpha) * pts_t
        for start in range(0, len(samples), chunk):
            x = samples[start : start + chunk]
            idx = np.argmin(a2_n2 - x @ two_a_pt, axis=1)
            matched = pts[idx]
            num += float(np.sum(x * matched))
            den += float(np.sum(matched * matched))
        alpha_new = num / den
        if abs(alpha_new - alpha) < 1e-9:
            alpha = alpha_new
            break
        alpha = alpha_new

    mse = compute_4d_gaussian_mse(pts * alpha, seed=seed + 1, num_samples=500_000)
    return float(alpha), mse


def compute_4d_gaussian_mse(
    codebook: np.ndarray,
    seed: int = 20261229,
    num_samples: int = 400_000,
) -> float:
    """Compute Monte Carlo per-coordinate MSE of a 4D codebook on isotropic N(0, I_4)."""
    cb = np.asarray(codebook, dtype=np.float64)
    if cb.ndim != 2 or cb.shape[1] != 4:
        raise ValueError(f"Expected codebook shape (K, 4), got {cb.shape}")
    cb_t = cb.T
    cb_norm2 = np.sum(cb * cb, axis=1, keepdims=True).T  # (1, K)

    rng = np.random.default_rng(seed)
    half = num_samples // 2
    h_draws = rng.standard_normal((half, 4))
    samples = np.vstack([h_draws, -h_draws]) if num_samples % 2 == 0 else np.vstack(
        [h_draws, -h_draws, rng.standard_normal((1, 4))]
    )

    total_sq_err = 0.0
    chunk = 100_000
    for start in range(0, len(samples), chunk):
        x = samples[start : start + chunk]
        x_norm2 = np.sum(x * x, axis=1)
        min_adj = np.min(cb_norm2 - 2.0 * (x @ cb_t), axis=1)
        total_sq_err += float(np.sum(np.maximum(0.0, x_norm2 + min_adj)))
    return total_sq_err / (len(samples) * 4.0)


def generate_hurwitz_4d_vq_codebook(
    seed: int = 20261229,
    num_samples: int = 400_000,
    iters: int = 40,
) -> np.ndarray:
    """Deterministically generate the 256-centroid 4D Gaussian VQ codebook.

    Initialized on the exact 256 closed Hurwitz quaternion orbits and refined via
    antipodally symmetric Lloyd-Max iterations exclusively on synthetic isotropic
    N(0, I_4) draws (ZERO LLM data).
    """
    centers = enumerate_hurwitz_256_pure().copy()
    rng = np.random.default_rng(seed)
    half = num_samples // 2
    h_draws = rng.standard_normal((half, 4))
    if num_samples % 2 == 0:
        samples = np.vstack([h_draws, -h_draws])
    else:
        samples = np.vstack([h_draws, -h_draws, rng.standard_normal((1, 4))])

    n_total = len(samples)
    chunk = 100_000

    for _ in range(iters):
        c_t = centers.T
        c_norm2 = np.sum(centers * centers, axis=1, keepdims=True).T  # (1, 256)

        sums = np.zeros_like(centers)
        counts = np.zeros(256, dtype=np.int64)
        for start in range(0, n_total, chunk):
            x = samples[start : start + chunk]
            idx = np.argmin(c_norm2 - 2.0 * (x @ c_t), axis=1)
            counts += np.bincount(idx, minlength=256)
            for dim_i in range(4):
                sums[:, dim_i] += np.bincount(idx, weights=x[:, dim_i], minlength=256)

        new_centers = centers.copy()
        alive = counts > 0
        new_centers[alive] = sums[alive] / counts[alive, None]
        if np.max(np.abs(new_centers - centers)) < 1e-6:
            centers = new_centers
            break
        centers = new_centers

    return centers.astype(np.float64)


def verify_codebook_sha256(
    path: Path = CODEBOOK_HURWITZ4D_PATH,
    expected_sha256: str = CODEBOOK_HURWITZ4D_SHA256,
) -> bytes:
    """Read raw codebook bytes and verify exact SHA-256 digest (tamper-proof check)."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing Hurwitz-4D VQ codebook artifact: {path}")
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}"
        )
    return raw


def get_hurwitz_4d_vq_codebook() -> np.ndarray:
    """Load the precomputed Hurwitz-seeded 4D Gaussian VQ codebook with SHA-256 verification.

    Instant (<1ms) tamper-proof load from `codebook_hurwitz4d.npy`.
    Returns a fresh `float64[256, 4]` array.
    """
    raw = verify_codebook_sha256(CODEBOOK_HURWITZ4D_PATH, CODEBOOK_HURWITZ4D_SHA256)
    arr = np.load(io.BytesIO(raw), allow_pickle=False)
    if arr.shape != (256, 4) or arr.dtype != np.float64:
        raise ValueError(
            f"Invalid codebook_hurwitz4d.npy format: expected float64 (256, 4), got {arr.dtype} {arr.shape}"
        )
    return arr


def verify_shannon_entropy_conservation(probs: np.ndarray, lut: np.ndarray) -> float:
    """Verify exact Shannon entropy conservation |H(X) - H(lut(X))| in bits.

    Computes the exact pushforward distribution P(lut(X) = y) = sum_{x: lut[x]=y} P(X = x),
    so any bijection yields |ΔH| ≈ 0 while any colliding map yields strictly positive |ΔH|.
    """
    p = np.asarray(probs, dtype=np.float64)
    table = np.asarray(lut, dtype=np.int64)
    if p.ndim != 1 or table.ndim != 1 or p.shape[0] != table.shape[0]:
        raise ValueError(
            f"probs and lut must be 1D arrays of equal length, got {p.shape} and {table.shape}"
        )
    if np.any(p < 0.0) or not np.all(np.isfinite(p)):
        raise ValueError("probs must be finite and non-negative")
    total = float(np.sum(p))
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"probs must sum to 1.0 (within 1e-6), got {total}")
    n = p.shape[0]
    if np.any(table < 0) or np.any(table >= n):
        raise ValueError(f"lut entries must be in [0, {n - 1}]")

    p_out = np.zeros_like(p)
    np.add.at(p_out, table, p)

    mask_in = p > 0.0
    mask_out = p_out > 0.0
    h_in = -float(np.sum(p[mask_in] * np.log2(p[mask_in])))
    h_out = -float(np.sum(p_out[mask_out] * np.log2(p_out[mask_out])))
    return abs(h_in - h_out)
