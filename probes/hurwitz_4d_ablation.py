"""Micro-probe comparing 2D 16-state vs 4D 256-state Hurwitz/D4-lattice & Hurwitz-VQ codebooks
at the EXACT same 2.500 bpw (16 bytes uint8 + 4 bytes fp16 per 64 elements = 6.40x vs FP16)
on real Qwen2.5-0.5B-Instruct 24-layer post-RoPE KV tensors.
"""

from __future__ import annotations

import itertools
import json
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from stage_gate_probe import (
    build_coprime_perm_and_signs,
    build_hadamard_64,
    build_hurwitz_orthogonal_64,
    compute_optimal_2d_gaussian_codebook,
    q_kivi_asym_64,
)


def enumerate_hurwitz_shells() -> dict[int, np.ndarray]:
    """Enumerate exact Hurwitz integer quaternions H = Z^4 U (Z + 1/2)^4 by squared norm."""
    shells: dict[int, list[tuple[float, float, float, float]]] = {}
    # Integer lattice Z^4
    for coords in itertools.product(range(-3, 4), repeat=4):
        n2 = sum(c * c for c in coords)
        if 0 <= n2 <= 6:
            shells.setdefault(n2, []).append(tuple(float(c) for c in coords))
    # Half-integer coset (Z + 1/2)^4
    for coords in itertools.product([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], repeat=4):
        n2 = int(round(sum(c * c for c in coords)))
        if 0 <= n2 <= 6:
            shells.setdefault(n2, []).append(coords)
    return {k: np.array(v, dtype=np.float64) for k, v in sorted(shells.items())}


def build_pure_hurwitz_256(shells: dict[int, np.ndarray], samples_4d: np.ndarray) -> tuple[np.ndarray, float]:
    """Pure algebraic Hurwitz lattice codebook of 256 points (zero learned angles; only 1 global scale or per-shell radii):
      - 1 origin (norm^2 = 0)
      - 24 Hurwitz units (norm^2 = 1)
      - 24 norm^2 = 2 points
      - 96 norm^2 = 3 points
      - 24 norm^2 = 4 points
      - 87 of 144 norm^2 = 5? Better: check 16+24+24+96+96 or 0+24+24+96+24+88 -> wait:
        Look at exact closed Hurwitz subsets:
        Wait: 24 (n2=1) + 24 (n2=2) + 96 (n2=3) + 24 (n2=4) = 168 points;
        Or half-integer coset + integer coset shells!
        Let's check exact radial shells of D4/Hurwitz:
        n2=0: 1, n2=1: 24, n2=2: 24, n2=3: 96, n2=4: 24, n2=5: 144, n2=6: 96.
        Take 24 (n2=1) + 24 (n2=2) + 96 (n2=3) + 24 (n2=4) + 88 well-spaced from n2=5?
        Even cleaner: 16 (±1/2)^4 + 8 (±1,0,0,0) = 24 (n2=1).
        Take:
          - 16 half-int (n2=1, r1)  +  8 axis (n2=1, r1) = 24
          - 24 (n2=2, r2)
          - 96 (n2=3, r3)
          - 24 (n2=4, r4)
          - 88 from n2=5? Or just optimize a single uniform lattice scale alpha * H_256!
    """
    # Exact Hurwitz subsets summing to 256:
    # Check Z^4 vs (Z+1/2)^4 counts per shell:
    # n2=0: 1 (int)
    # n2=1: 8 (int) + 16 (half) = 24
    # n2=2: 24 (int) = 24
    # n2=3: 32 (int) + 64 (half) = 96
    # n2=4: 24 (int) = 24
    # n2=5: 48 (int) + 96 (half) = 144 -> 96 (half) + 24+24+96+16?
    # Look! 16 (half n2=1) + 24 (int n2=2) + 96 (n2=3) + 24 (int n2=4) + 96 (half n2=5) = 256 EXACTLY!!
    # Wait: check 24 (n2=1) + 24 (n2=2) + 96 (n2=3) + 24 (n2=4) + 88? No, look at:
    # 16 (half n2=1) + 8 (int n2=1) + 24 (int n2=2) + 96 (n2=3) + 16 (half n2=1 scaled) ...
    # Even better: 16 + 24 + 96 + 24 + 96 = 256 (100% pure closed Hurwitz orbits under signed permutations!)
    # Let's also test: 24 (n2=1) + 24 (n2=2) + 96 (n2=3) + 16 (half n2=1 * 2) + 96 (half n2=5) = 256!
    s1_half = shells[1][np.all(np.abs(shells[1]) == 0.5, axis=1)]   # 16
    s1_int = shells[1][~np.all(np.abs(shells[1]) == 0.5, axis=1)]   # 8
    s2 = shells[2]                                                   # 24
    s3 = shells[3]                                                   # 96
    s4 = shells[4]                                                   # 24
    s5_half = shells[5][np.all(np.abs(shells[5] % 1.0) == 0.5, axis=1)]  # 96
    assert len(s1_half) == 16 and len(s1_int) == 8 and len(s2) == 24 and len(s3) == 96 and len(s4) == 24 and len(s5_half) == 96

    # Closed orbit union A: 24 (n2=1) + 24 (n2=2) + 96 (n2=3) + 16 (2*s1_half, n2=4) + 96 (s5_half, n2=5) = 256!
    # Wait: 2*s1_half = (±1, ±1, ±1, ±1) has norm^2 = 4 (16 points) — it IS the other Z^4 orbit of norm^2 = 4!
    s4_corners = np.array(list(itertools.product([-1.0, 1.0], repeat=4)), dtype=np.float64)  # 16 points, norm^2=4
    pts = np.vstack([shells[1], s2, s3, s4_corners, s5_half])
    assert pts.shape == (256, 4)
    # Find optimal single lattice scalar alpha for N(0, I_4)
    best_alpha, best_mse = 1.0, float("inf")
    # Fast vectorized search over alpha
    s_sub = samples_4d[:80_000]
    s_norm2 = np.sum(s_sub * s_sub, axis=1, keepdims=True)
    for alpha in np.linspace(0.75, 1.20, 46):
        c = pts * alpha
        c_norm2 = np.sum(c * c, axis=1, keepdims=True).T
        d2 = s_norm2 + c_norm2 - 2.0 * (s_sub @ c.T)
        mse = float(np.mean(np.min(d2, axis=1)) / 4.0)
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
    return pts * best_alpha, best_mse


def build_hurwitz_refined_4d_vq(init_pts: np.ndarray, samples_4d: np.ndarray, iters: int = 35) -> tuple[np.ndarray, float]:
    """Refine the 256-point Hurwitz lattice codebook via Lloyd-Max on isotropic N(0, I_4)
    to obtain the optimal 4D 2-bit spherical-lattice codebook."""
    centers = init_pts.copy()
    x_norm2 = np.sum(samples_4d * samples_4d, axis=1, keepdims=True)
    for _ in range(iters):
        c_norm2 = np.sum(centers * centers, axis=1, keepdims=True).T
        d2 = x_norm2 + c_norm2 - 2.0 * (samples_4d @ centers.T)
        idx = np.argmin(d2, axis=1)
        new_c = np.zeros_like(centers)
        counts = np.bincount(idx, minlength=256)
        for dim_i in range(4):
            new_c[:, dim_i] = np.bincount(idx, weights=samples_4d[:, dim_i], minlength=256)
        alive = counts > 0
        new_c[alive] /= counts[alive, None]
        new_c[~alive] = centers[~alive]
        if np.max(np.abs(new_c - centers)) < 1e-5:
            centers = new_c
            break
        centers = new_c
    c_norm2 = np.sum(centers * centers, axis=1, keepdims=True).T
    d2 = x_norm2 + c_norm2 - 2.0 * (samples_4d @ centers.T)
    mse = float(np.mean(np.min(d2, axis=1)) / 4.0)
    return centers, mse


def make_4d_quantizer(M: np.ndarray, codebook_4d: np.ndarray, refine_steps: int = 1):
    M_T = M.T
    c_norm2 = np.sum(codebook_4d * codebook_4d, axis=1, keepdims=True).T  # (1, 256)

    def quant_fn(x: np.ndarray) -> np.ndarray:
        orig = x.shape
        g = x.reshape(-1, 64).astype(np.float64)
        mu = np.mean(g, axis=1, keepdims=True).astype(np.float16).astype(np.float64)
        centered = g - mu
        z = centered @ M_T  # (B, 64)
        rms = np.sqrt(np.mean(z * z, axis=1, keepdims=True))
        xi = np.where(rms > 1e-12, rms, 1.0)

        for step in range(refine_steps):
            zn = (z / xi).reshape(-1, 4)  # (B*16, 4)
            # argmin ||zn - c||^2 == argmin (||c||^2 - 2 zn @ c^T)
            scores = c_norm2 - 2.0 * (zn @ codebook_4d.T)
            idx = np.argmin(scores, axis=1)
            c_hat = codebook_4d[idx].reshape(-1, 64)
            denom = np.sum(c_hat * c_hat, axis=1, keepdims=True)
            xi_new = np.where(denom > 1e-12, np.sum(z * c_hat, axis=1, keepdims=True) / denom, 0.0)
            xi = np.where(xi_new > 1e-12, xi_new, 1.0)

        xi_fp16 = xi_new.astype(np.float16).astype(np.float64)
        z_hat = c_hat * xi_fp16
        return ((z_hat @ M) + mu).reshape(orig)

    return quant_fn


def main() -> None:
    t0 = time.perf_counter()
    shells = enumerate_hurwitz_shells()
    print("Hurwitz shell counts:", {k: len(v) for k, v in shells.items()})

    rng = np.random.default_rng(20261229)
    samples_4d = rng.standard_normal((300_000, 4))
    cb4d_pure, mse_pure = build_pure_hurwitz_256(shells, samples_4d)
    cb4d_opt, mse_opt = build_hurwitz_refined_4d_vq(cb4d_pure, samples_4d, iters=30)
    cb2d, mse_2d = compute_optimal_2d_gaussian_codebook()
    print(f"[Theory N(0,1) 2-bit MSE] 1D NF2=0.11794 | 2D-16 VQ={mse_2d:.5f} | 4D-256 Pure Hurwitz={mse_pure:.5f} | 4D-256 Hurwitz-VQ={mse_opt:.5f}")

    # Test on real Qwen2.5-0.5B-Instruct 24 layers
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).to(device)
    model.eval()
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x for x in ds["text"] if len(x.strip()) > 0)
    input_ids = tok(text, return_tensors="pt")["input_ids"][:, :1024].to(device)
    with torch.no_grad():
        cache = model(input_ids, use_cache=True).past_key_values

    H64 = build_hadamard_64()
    Q_hurwitz = build_hurwitz_orthogonal_64()
    perm64, signs64 = build_coprime_perm_and_signs(64)
    P64 = np.eye(64)[perm64]
    M_had = H64 @ (signs64[:, None] * P64)
    M_hur = Q_hurwitz @ (signs64[:, None] * P64)

    q_4d_pure_h = make_4d_quantizer(M_had, cb4d_pure, refine_steps=1)
    q_4d_opt_h1 = make_4d_quantizer(M_had, cb4d_opt, refine_steps=1)
    q_4d_opt_h2 = make_4d_quantizer(M_had, cb4d_opt, refine_steps=2)
    q_4d_opt_q2 = make_4d_quantizer(M_hur, cb4d_opt, refine_steps=2)

    res_k = {n: [] for n in ["kivi", "4d_pure_hurwitz", "4d_vq_1step", "4d_vq_2step_had", "4d_vq_2step_hur"]}
    res_v = {n: [] for n in ["kivi", "4d_pure_hurwitz", "4d_vq_1step", "4d_vq_2step_had", "4d_vq_2step_hur"]}

    for li in range(len(cache.layers)):
        k = cache.layers[li].keys.detach().float().cpu().numpy()
        v = cache.layers[li].values.detach().float().cpu().numpy()
        kn, vn = float(np.mean(k * k)), float(np.mean(v * v))

        def eval_pc(fn):
            kt = np.transpose(k, (0, 1, 3, 2))
            q = np.transpose(fn(kt), (0, 1, 3, 2))
            return float(np.mean((k - q) ** 2) / kn)

        def eval_pt(fn):
            q = fn(v)
            return float(np.mean((v - q) ** 2) / vn)

        res_k["kivi"].append(eval_pc(q_kivi_asym_64))
        res_k["4d_pure_hurwitz"].append(eval_pc(q_4d_pure_h))
        res_k["4d_vq_1step"].append(eval_pc(q_4d_opt_h1))
        res_k["4d_vq_2step_had"].append(eval_pc(q_4d_opt_h2))
        res_k["4d_vq_2step_hur"].append(eval_pc(q_4d_opt_q2))

        res_v["kivi"].append(eval_pt(q_kivi_asym_64))
        res_v["4d_pure_hurwitz"].append(eval_pt(q_4d_pure_h))
        res_v["4d_vq_1step"].append(eval_pt(q_4d_opt_h1))
        res_v["4d_vq_2step_had"].append(eval_pt(q_4d_opt_h2))
        res_v["4d_vq_2step_hur"].append(eval_pt(q_4d_opt_q2))

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "theory_mse_N01": {
            "1d_lloyd_max": 0.11794,
            "2d_16_vq": round(mse_2d, 5),
            "4d_256_pure_hurwitz": round(mse_pure, 5),
            "4d_256_hurwitz_vq": round(mse_opt, 5),
        },
        "real_qwen05b_K_rel_mse": {k: round(float(np.mean(v)), 5) for k, v in res_k.items()},
        "real_qwen05b_V_rel_mse": {k: round(float(np.mean(v)), 5) for k, v in res_v.items()},
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
