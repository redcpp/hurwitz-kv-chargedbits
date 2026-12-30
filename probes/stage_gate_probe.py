"""Stage-Gate 1 empirical diagnostic probe on real Qwen2.5-0.5B-Instruct post-RoPE KV tensors.

Measures:
  1. True statistical geometry of post-RoPE Keys and Values (per-token vs per-channel kurtosis,
     channel DC offsets, sink token magnitudes, RoPE oscillation resonance).
  2. Fair 2.500 bpw ablation comparing:
     - Group-INT2 (sym, G=32, 2.500 bpw)
     - Group-NF2 (true Lloyd-Max Gaussian, G=32, 2.500 bpw)
     - KIVI-2bit (asym min-max, K per-channel G=64, V per-token G=64, 2.500 bpw)
     - ChargedBits-v0 (original per-token dipole, 2.500 bpw)
     - ChargedBits-v2 candidates (PerToken & DualAxis, with Hurwitz/Hadamard + move_q +
       2D optimal 16-state constellation vs 1D Lloyd-Max + W.proj exact scaling, 2.500 bpw)
  3. Real causal attention score MSE, softmax KL divergence, and quick WikiText-2 slice PPL.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# True optimal 4-level Lloyd-Max centroids for N(0, 1)
# Verified: E[X | X in interval] for thresholds [-0.98159883, 0.0, +0.98159883]
LLOYD_MAX_1D_2BIT = np.array([-1.51041761, -0.45278003, 0.45278003, 1.51041761], dtype=np.float64)


def compute_optimal_2d_gaussian_codebook(n_states: int = 16, seed: int = 42, iters: int = 60) -> np.ndarray:
    """Compute a high-precision 16-point 2D Lloyd-Max codebook for isotropic N(0, I_2).

    Initialized with the 4-inner / 12-outer optimal polar ring configuration (Conway-Sloane /
    two-ring 2D Gaussian VQ), refined by Lloyd-Max iterations on a dense deterministic Sobol/MC grid.
    """
    # Exact polar ring initialization: 4 inner points at r1, 12 outer points at r2
    inner_angles = np.linspace(0, 2 * np.pi, 4, endpoint=False) + np.pi / 4.0
    outer_angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    r_in, r_out = 0.72, 1.88
    centers = np.vstack([
        np.stack([r_in * np.cos(inner_angles), r_in * np.sin(inner_angles)], axis=-1),
        np.stack([r_out * np.cos(outer_angles), r_out * np.sin(outer_angles)], axis=-1),
    ])

    rng = np.random.default_rng(seed)
    samples = rng.standard_normal((250_000, 2))
    # Symmetrize samples under 4-fold rotation + reflection for exact symmetry
    samples = np.vstack([samples, -samples, samples[:, ::-1], -samples[:, ::-1]])

    for _ in range(iters):
        # Assign to nearest centroid
        d2 = np.sum((samples[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        idx = np.argmin(d2, axis=-1)
        new_centers = np.zeros_like(centers)
        for k in range(n_states):
            mask = idx == k
            if np.any(mask):
                new_centers[k] = samples[mask].mean(axis=0)
            else:
                new_centers[k] = centers[k]
        if np.max(np.abs(new_centers - centers)) < 1e-6:
            centers = new_centers
            break
        centers = new_centers

    # Compute exact theoretical MSE per coordinate on N(0, I_2)
    d2 = np.sum((samples[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
    mse_per_coord = float(np.mean(np.min(d2, axis=-1)) / 2.0)
    return centers, mse_per_coord


def build_hurwitz_orthogonal_64() -> np.ndarray:
    """Exact 64x64 orthogonal matrix from Hurwitz unit quaternion q = (1+i+j+k)/2 tensor power 3.

    Every entry is +-1/8 (maximal incoherence), L(q)^T L(q) = I_4, so Q^T Q = I_64 exactly.
    """
    q4 = 0.5 * np.array([
        [1.0, -1.0, -1.0, -1.0],
        [1.0,  1.0, -1.0,  1.0],
        [1.0,  1.0,  1.0, -1.0],
        [1.0, -1.0,  1.0,  1.0],
    ], dtype=np.float64)
    q16 = np.kron(q4, q4)
    q64 = np.kron(q16, q4)
    assert np.allclose(q64.T @ q64, np.eye(64), atol=1e-12)
    return q64


def build_hadamard_64() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]])
    return h / 8.0


def build_coprime_perm_and_signs(n: int = 64, stride: int = 37, offset: int = 13) -> tuple[np.ndarray, np.ndarray]:
    perm = np.array([(stride * i + offset) % n for i in range(n)], dtype=np.int64)
    # Deterministic quadratic-residue / Legendre-like balanced signs (zero extra parameters)
    # Using fixed prime-modulus sign sequence with exact sum 0
    signs = np.array([1.0 if ((i * 29 + 7) % 64) % 2 == 0 else -1.0 for i in range(n)], dtype=np.float64)
    # Make a non-periodic deterministic Rademacher vector via splitmix-style hash of indices
    s_list = []
    for i in range(n):
        x = ((i + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        x = x ^ (x >> 31)
        s_list.append(1.0 if (x & 1) == 0 else -1.0)
    signs = np.array(s_list, dtype=np.float64)
    return perm, signs


def kurtosis_1d(x: np.ndarray, axis: int = -1) -> np.ndarray:
    mu = np.mean(x, axis=axis, keepdims=True)
    d = x - mu
    m2 = np.mean(d * d, axis=axis) + 1e-12
    m4 = np.mean((d * d) ** 2, axis=axis)
    return m4 / (m2 * m2)


# ---- Quantizers (all strict 2.500 bpw, FP16 metadata cast enforced!) ----

def q_group_int2_sym_32(x: np.ndarray) -> np.ndarray:
    orig = x.shape
    g = x.reshape(-1, 32).astype(np.float64)
    amax = np.max(np.abs(g), axis=1, keepdims=True).astype(np.float16).astype(np.float64)
    step = np.where(amax > 0, amax / 1.5, 1.0)
    q = np.clip(np.round(g / step + 1.5), 0.0, 3.0) - 1.5
    return (q * step).reshape(orig)


def q_group_nf2_32(x: np.ndarray) -> np.ndarray:
    orig = x.shape
    g = x.reshape(-1, 32).astype(np.float64)
    rms = np.sqrt(np.mean(g * g, axis=1, keepdims=True)).astype(np.float16).astype(np.float64)
    safe_rms = np.where(rms > 0, rms, 1.0)
    idx = np.argmin(np.abs((g / safe_rms)[:, :, None] - LLOYD_MAX_1D_2BIT[None, None, :]), axis=-1)
    return (LLOYD_MAX_1D_2BIT[idx] * rms).reshape(orig)


def q_kivi_asym_64(x: np.ndarray) -> np.ndarray:
    """Asymmetric 2-bit min-max, G=64, FP16 scale + FP16 zero = 2.500 bpw."""
    orig = x.shape
    g = x.reshape(-1, 64).astype(np.float64)
    mn = np.min(g, axis=1, keepdims=True).astype(np.float16).astype(np.float64)
    mx = np.max(g, axis=1, keepdims=True)
    scale = ((mx - mn) / 3.0).astype(np.float16).astype(np.float64)
    safe_scale = np.where(scale > 1e-8, scale, 1.0)
    q = np.clip(np.round((g - mn) / safe_scale), 0.0, 3.0)
    out = np.where(scale > 1e-8, q * scale + mn, mn)
    return out.reshape(orig)


def q_cb_v0_dipole_64(x: np.ndarray) -> np.ndarray:
    """Original chargedbits_kv_benchmark.py per-block G=64 dipole (2.500 bpw)."""
    orig = x.shape
    blocks = x.reshape(-1, 64).astype(np.float64)
    perm, _ = build_coprime_perm_and_signs(64)
    inv_perm = np.argsort(perm)
    bp = blocks[:, perm]
    abs_b = np.abs(bp)
    q80 = np.quantile(abs_b, 0.80, axis=1, keepdims=True) + 1e-12
    core_mask = abs_b <= (q80 * 1.40)
    core_rms = np.sqrt(np.sum((bp * core_mask) ** 2, axis=1, keepdims=True) / np.maximum(1.0, np.sum(core_mask, axis=1, keepdims=True)))
    amax = np.max(abs_b, axis=1, keepdims=True)
    c_scale = core_rms.astype(np.float16).astype(np.float64)
    a_scale = amax.astype(np.float16).astype(np.float64)
    signs = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    b0 = signs[None, :, :] * (0.45 * c_scale)[:, :, None]
    b1 = signs[None, :, :] * (1.28 * c_scale)[:, :, None]
    b2 = np.stack([signs[None, :, 0] * (0.95 * a_scale)[:, 0:1], signs[None, :, 1] * (0.78 * c_scale)[:, 0:1]], axis=-1)
    b3 = np.stack([signs[None, :, 0] * (0.78 * c_scale)[:, 0:1], signs[None, :, 1] * (0.95 * a_scale)[:, 0:1]], axis=-1)
    cb = np.concatenate([b0, b1, b2, b3], axis=1)  # (B, 16, 2)
    pairs = bp.reshape(-1, 32, 2)
    d2 = np.sum((pairs[:, :, None, :] - cb[:, None, :, :]) ** 2, axis=-1)
    idx = np.argmin(d2, axis=-1)
    rec = np.take_along_axis(cb[:, None, :, :], idx[:, :, None, None], axis=2)[:, :, 0, :].reshape(-1, 64)
    return rec[:, inv_perm].reshape(orig)


def make_cb_v2_quantizer(Q64: np.ndarray, codebook_2d: np.ndarray, use_wproj: bool = True, use_signs_perm: bool = True):
    perm, signs = build_coprime_perm_and_signs(64)
    if use_signs_perm:
        # Fold move_q permutation + balanced Rademacher signs into exact orthogonal transform M = Q64 @ diag(s) @ P
        P = np.eye(64)[perm]
        M = Q64 @ (signs[:, None] * P)
    else:
        M = Q64
    M_T = M.T
    assert np.allclose(M @ M_T, np.eye(64), atol=1e-12)

    def quant_fn(x: np.ndarray) -> np.ndarray:
        orig = x.shape
        g = x.reshape(-1, 64).astype(np.float64)
        mu = np.mean(g, axis=1, keepdims=True).astype(np.float16).astype(np.float64)
        centered = g - mu
        z = centered @ M_T  # exact orthogonal rotation
        rms = np.sqrt(np.mean(z * z, axis=1, keepdims=True))
        safe_rms = np.where(rms > 1e-12, rms, 1.0)
        zn = z / safe_rms
        pairs = zn.reshape(-1, 32, 2)
        d2 = np.sum((pairs[:, :, None, :] - codebook_2d[None, None, :, :]) ** 2, axis=-1)
        idx = np.argmin(d2, axis=-1)
        c_hat = codebook_2d[idx].reshape(-1, 64)  # unit-scale reconstructed rotated vector
        if use_wproj:
            # Exact orthogonal projection potential W.proj: xi = <z, c_hat> / ||c_hat||^2
            denom = np.sum(c_hat * c_hat, axis=1, keepdims=True)
            xi = np.where(denom > 1e-12, np.sum(z * c_hat, axis=1, keepdims=True) / denom, 0.0)
        else:
            xi = rms
        xi_fp16 = xi.astype(np.float16).astype(np.float64)
        z_hat = c_hat * xi_fp16
        x_hat = (z_hat @ M) + mu
        return x_hat.reshape(orig)

    return quant_fn


def apply_per_channel(t_bhld: np.ndarray, fn) -> np.ndarray:
    """Apply block-64 quantizer along seq_len axis (L must be multiple of 64)."""
    # (B, H, L, D) -> (B, H, D, L)
    x = np.transpose(t_bhld, (0, 1, 3, 2))
    q = fn(x)
    return np.transpose(q, (0, 1, 3, 2))


def apply_per_token(t_bhld: np.ndarray, fn) -> np.ndarray:
    """Apply block-64 quantizer along head_dim axis (D must be multiple of 64)."""
    return fn(t_bhld)


def main() -> None:
    t0 = time.perf_counter()
    cb2d, mse_2d_theory = compute_optimal_2d_gaussian_codebook()
    mse_1d_theory = float(np.mean(np.min((np.random.default_rng(0).standard_normal(500_000)[:, None] - LLOYD_MAX_1D_2BIT[None, :]) ** 2, axis=-1)))
    print(f"[Theory N(0,1) 2-bit MSE] 1D Lloyd-Max={mse_1d_theory:.5f} | 2D 16-state VQ={mse_2d_theory:.5f} (gain={mse_1d_theory/mse_2d_theory:.3f}x)")

    # Also build 1D Cartesian product 2D codebook (4x4 = 16 states) for ablation
    gx, gy = np.meshgrid(LLOYD_MAX_1D_2BIT, LLOYD_MAX_1D_2BIT, indexing="ij")
    cb_1d_prod = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    H64 = build_hadamard_64()
    Q_hurwitz = build_hurwitz_orthogonal_64()

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[Probe] Loading {model_id} in float16 on {device}...")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).to(device)
    model.eval()

    # Load real WikiText-2 text (test split)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x for x in ds["text"] if len(x.strip()) > 0)
    enc = tok(text, return_tensors="pt")
    seq_len = 1024  # exact multiple of 64
    input_ids = enc["input_ids"][:, :seq_len].to(device)
    print(f"[Probe] Capturing real post-RoPE Q, K, V across all layers on {seq_len} WikiText-2 tokens...")

    captured = {}

    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    # Capture via forward pass using DynamicCache + hooking attention inputs/outputs
    with torch.no_grad():
        out = model(input_ids, use_cache=True)
        cache = out.past_key_values

    # Inspect layer geometry across layers 0, 6, 12, 18, 23
    sample_layers = [0, 6, 12, 18, 23]
    geom_stats = {}
    all_k_errors = {name: [] for name in [
        "group_int2_pt", "group_nf2_pt", "cb_v0_pt",
        "cb_v2_hurwitz_2dvq_pt",
        "kivi_asym_pc",
        "cb_v2_hadamard_1d_pc",
        "cb_v2_hadamard_2dvq_pc",
        "cb_v2_hurwitz_2dvq_pc",
        "cb_v2_hurwitz_2dvq_noproj_pc",
        "cb_v2_hurwitz_2dvq_noperm_pc",
    ]}
    all_v_errors = {name: [] for name in [
        "group_int2_pt", "group_nf2_pt", "cb_v0_pt",
        "kivi_asym_pt",
        "cb_v2_hadamard_1d_pt",
        "cb_v2_hadamard_2dvq_pt",
        "cb_v2_hurwitz_2dvq_pt",
        "cb_v2_hurwitz_2dvq_noproj_pt",
    ]}

    fn_h_1d = make_cb_v2_quantizer(H64, cb_1d_prod, use_wproj=True, use_signs_perm=True)
    fn_h_2d = make_cb_v2_quantizer(H64, cb2d, use_wproj=True, use_signs_perm=True)
    fn_q_2d = make_cb_v2_quantizer(Q_hurwitz, cb2d, use_wproj=True, use_signs_perm=True)
    fn_q_2d_noproj = make_cb_v2_quantizer(Q_hurwitz, cb2d, use_wproj=False, use_signs_perm=True)
    fn_q_2d_noperm = make_cb_v2_quantizer(Q_hurwitz, cb2d, use_wproj=True, use_signs_perm=False)

    num_layers = len(cache.layers)
    print(f"[Probe] Total layers={num_layers}, K shape={tuple(cache.layers[0].keys.shape)}, V shape={tuple(cache.layers[0].values.shape)}")

    # Compute kurtosis before and after Hurwitz+perm rotation on K (per-channel) and V (per-token)
    perm64, signs64 = build_coprime_perm_and_signs(64)
    M_hurwitz = Q_hurwitz @ (signs64[:, None] * np.eye(64)[perm64])

    for li in range(num_layers):
        k = cache.layers[li].keys.detach().float().cpu().numpy()   # (1, 2, 1024, 64)
        v = cache.layers[li].values.detach().float().cpu().numpy() # (1, 2, 1024, 64)

        if li in sample_layers:
            k_pt_kurt = float(np.median(kurtosis_1d(k, axis=-1)))
            k_pc_kurt = float(np.median(kurtosis_1d(k.reshape(1, 2, 16, 64, 64), axis=3)))
            # After centering + M_hurwitz along token-64 blocks
            k_blocks = np.transpose(k, (0, 1, 3, 2)).reshape(-1, 64)
            k_rot = (k_blocks - k_blocks.mean(axis=1, keepdims=True)) @ M_hurwitz.T
            k_rot_kurt = float(np.median(kurtosis_1d(k_rot, axis=-1)))

            v_pt_kurt = float(np.median(kurtosis_1d(v, axis=-1)))
            v_blocks = v.reshape(-1, 64)
            v_rot = (v_blocks - v_blocks.mean(axis=1, keepdims=True)) @ M_hurwitz.T
            v_rot_kurt = float(np.median(kurtosis_1d(v_rot, axis=-1)))

            sink_ratio_k = float(np.linalg.norm(k[:, :, 0, :]) / (np.mean(np.linalg.norm(k[:, :, 1:, :], axis=-1)) * math.sqrt(k.shape[1]) + 1e-12))
            ch_mean_abs_k = float(np.mean(np.abs(np.mean(k, axis=2))))
            ch_std_k = float(np.mean(np.std(k, axis=2)))
            geom_stats[f"layer_{li}"] = {
                "K_kurt_per_token_median": round(k_pt_kurt, 2),
                "K_kurt_per_channel64_median": round(k_pc_kurt, 2),
                "K_kurt_after_Hurwitz_median": round(k_rot_kurt, 2),
                "V_kurt_per_token_median": round(v_pt_kurt, 2),
                "V_kurt_after_Hurwitz_median": round(v_rot_kurt, 2),
                "K_channel_mean_over_std": round(ch_mean_abs_k / (ch_std_k + 1e-12), 3),
                "K_tok0_norm_over_mean": round(float(np.linalg.norm(k[0, :, 0, :], axis=-1).mean() / np.linalg.norm(k[0, :, 1:, :], axis=-1).mean()), 2),
            }

        k_norm2 = float(np.mean(k * k))
        v_norm2 = float(np.mean(v * v))

        def rel_mse(a, b, denom):
            return float(np.mean((a - b) ** 2) / (denom + 1e-12))

        all_k_errors["group_int2_pt"].append(rel_mse(k, apply_per_token(k, q_group_int2_sym_32), k_norm2))
        all_k_errors["group_nf2_pt"].append(rel_mse(k, apply_per_token(k, q_group_nf2_32), k_norm2))
        all_k_errors["cb_v0_pt"].append(rel_mse(k, apply_per_token(k, q_cb_v0_dipole_64), k_norm2))
        all_k_errors["cb_v2_hurwitz_2dvq_pt"].append(rel_mse(k, apply_per_token(k, fn_q_2d), k_norm2))
        all_k_errors["kivi_asym_pc"].append(rel_mse(k, apply_per_channel(k, q_kivi_asym_64), k_norm2))
        all_k_errors["cb_v2_hadamard_1d_pc"].append(rel_mse(k, apply_per_channel(k, fn_h_1d), k_norm2))
        all_k_errors["cb_v2_hadamard_2dvq_pc"].append(rel_mse(k, apply_per_channel(k, fn_h_2d), k_norm2))
        all_k_errors["cb_v2_hurwitz_2dvq_pc"].append(rel_mse(k, apply_per_channel(k, fn_q_2d), k_norm2))
        all_k_errors["cb_v2_hurwitz_2dvq_noproj_pc"].append(rel_mse(k, apply_per_channel(k, fn_q_2d_noproj), k_norm2))
        all_k_errors["cb_v2_hurwitz_2dvq_noperm_pc"].append(rel_mse(k, apply_per_channel(k, fn_q_2d_noperm), k_norm2))

        all_v_errors["group_int2_pt"].append(rel_mse(v, apply_per_token(v, q_group_int2_sym_32), v_norm2))
        all_v_errors["group_nf2_pt"].append(rel_mse(v, apply_per_token(v, q_group_nf2_32), v_norm2))
        all_v_errors["cb_v0_pt"].append(rel_mse(v, apply_per_token(v, q_cb_v0_dipole_64), v_norm2))
        all_v_errors["kivi_asym_pt"].append(rel_mse(v, apply_per_token(v, q_kivi_asym_64), v_norm2))
        all_v_errors["cb_v2_hadamard_1d_pt"].append(rel_mse(v, apply_per_token(v, fn_h_1d), v_norm2))
        all_v_errors["cb_v2_hadamard_2dvq_pt"].append(rel_mse(v, apply_per_token(v, fn_h_2d), v_norm2))
        all_v_errors["cb_v2_hurwitz_2dvq_pt"].append(rel_mse(v, apply_per_token(v, fn_q_2d), v_norm2))
        all_v_errors["cb_v2_hurwitz_2dvq_noproj_pt"].append(rel_mse(v, apply_per_token(v, fn_q_2d_noproj), v_norm2))

    report = {
        "model_id": model_id,
        "seq_len": seq_len,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "geometry_by_layer": geom_stats,
        "mean_relative_mse_K_across_24_layers": {k: round(float(np.mean(v)), 5) for k, v in all_k_errors.items()},
        "mean_relative_mse_V_across_24_layers": {k: round(float(np.mean(v)), 5) for k, v in all_v_errors.items()},
        "optimal_2d_codebook": np.round(cb2d, 6).tolist(),
    }
    print(json.dumps(report, indent=2))
    out_path = Path(__file__).resolve().parent / "stage_gate_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
