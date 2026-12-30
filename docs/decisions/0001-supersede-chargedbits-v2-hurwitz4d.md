# ADR-0001: Supersede ChargedBits-v0 Dipole Quantizer with ChargedBits-v2 (Hurwitz-4D Orthogonal Lattice Quantizer)

- **Status:** Accepted (Updated Post-Audit 2026-12-29)
- **Date:** 2026-12-29
- **Workspace:** `/Users/diego/Documents/investigaciones/gln-cs-experiments/experiments/qwen_kv_chargedbits/`
- **Primary Mathematical Sources (Read-Only):**
  - `constantterm/gln` Level-1 constructive scaffolding (unconditional, independent of $H_0$):
    - `GaussianModel/Foundations/ChargedBits/Defs.lean`, `Charge.lean`, `ChargeProjections.lean` (`move_q`, `gate_q` with $\mathrm{ht}(\mathrm{graph}\,\gamma)=0$, `HasKurtosisBound`, and oblique charge projections motivating classical shape-gain orthogonal rescaling)
    - `GaussianModel/Foundations/Statement/Poisson.lean` & `Ramanujan/Statement.lean` (Hurwitz integer quaternions $\mathcal{H} = \mathbb{Z}^4 \cup (\mathbb{Z}+\frac{1}{2})^4$, exact $D_4$ densest 4D lattice shells)
  - Starting-point prototypes: `laboratorio/p02_charged_bits_quantizer.py`, `paquete-linkedin/chargedbits_kv_benchmark.py`.

## Context & Pre-Mortem Discovery (Stage-Gate 1)

Empirical inspection of real post-RoPE KV-cache tensors across all 24 layers of `Qwen/Qwen2.5-0.5B-Instruct` on `Salesforce/wikitext` (`wikitext-2-raw-v1`, 1024 tokens, FP16 on Apple M4 MPS) revealed three critical structural facts:

1. **Massive Channel-Wise DC Offsets in Qwen2.5 Keys:** Because Qwen2.5 uses learned biases on `k_proj`/`v_proj`, Layer 0 Keys exhibit `mean_abs_channel_mean / std = 4.699` and median per-token kurtosis `9.67` (with peak `|K| ≈ 130–150` in Layers 0–1). This also explains why standard zero-less symmetric 4-level `Group-INT2` (`{-a, -a/3, +a/3, +a}`, G=32) severely inflates Key norms (`||K_hat||/||K|| = 1.79`) and collapses when applied per-token; primary comparisons therefore anchor on `KIVI-2bit` (ICML 2024) and optimal Gaussian `Group-NF2` (Lloyd-Max RMS).
2. **ChargedBits-v0 Loses Badly to Real KIVI-2bit on Real Qwen2.5 Keys:**
   At the exact same physical budget (`2.500 bpw` = `20 bytes / 64 elements` = `6.40x` vs FP16):
   - `Group-INT2` (zero-less sym 4-level, per-token, G=32): K rel-MSE = `0.65070`, V rel-MSE = `0.38727`
   - `Group-NF2` (true Gaussian Lloyd-Max, per-token, G=32): K rel-MSE = `0.23130`, V rel-MSE = `0.16309`
   - `ChargedBits-v0` (original per-token dipole, G=64): K rel-MSE = `0.18086`, V rel-MSE = `0.16099`
   - `KIVI-2bit` (ICML 2024 asymmetric min-max, K per-channel / V per-token, G=64): **K rel-MSE = `0.04708`**, V rel-MSE = `0.29045`
   - Original `ChargedBits-v0` was **3.84x WORSE than `KIVI-2bit` on Keys** because it quantized Keys per-token symmetrically without subtracting per-channel means or decorrelating outliers.
3. **Why KIVI-2bit Still Leaves Significant Accuracy on the Table:**
   - Within each 64-element group, KIVI uses uniform 4-level min-max quantization, which wastes dynamic range whenever even a single spike/attention-sink outlier appears in the block and suffers ~`0.20–0.25` normalized MSE even on pure Gaussian draws.

## Decision (`Supersede-When` Triggered: `7.30x` K MSE Reduction vs v0)

We **supersede** `ChargedBits-v0` with **`ChargedBits-v2` (Hurwitz-4D Orthogonal Lattice Quantizer)** while preserving the **exact 2.500 bpw physical KV storage budget (`20 bytes / 64 elements = 6.40x` vs FP16)** and **100% zero-shot / zero-calibration operation** (no retraining, no calibration dataset):

For every block $x \in \mathbb{R}^{64}$ (grouped **per-channel along tokens** for Keys in Dual-Axis mode, and **per-token along `head_dim`** for Values and Per-Token mode):

1. **Equipotential Centering ($\mu \in \mathrm{FP16}$, 2 bytes):** Subtract block mean $\mu = \mathrm{fp16}(\bar{x})$, removing Qwen2.5's persistent channel DC bias.
2. **Zero-Parameter Incoherent Orthogonal Mixing ($M_{64} = H_{64}\,D_s\,P_{\text{move\_q}}$):**
   - Production uses normalized Walsh-Hadamard $H_{64}$ composed with coprime wire permutation `move_q` ($\gcd(37, 64)=1$) and deterministic balanced SplitMix64 Rademacher signs $D_s$ (destroying RoPE sinusoidal resonance). (`build_hurwitz_orthogonal_64()` $L(q_H)^{\otimes 3}$ is also verified in `primitives.py` and Stage-Gate 1 achieved nearly identical MSE `0.02505` vs `0.02478`).
   - Strictly orthogonal ($M_{64}^T M_{64} = I_{64}$, zero per-block parameters stored), driving empirical block kurtosis from `4–10+` down to sub-Gaussian `2.67–2.90 <= 3.0` (`HasKurtosisBound`).
3. **4D Hurwitz-Seeded 256-State Lattice Vector Quantization (`16 bytes uint8` = 2.000 bpw):**
   - Groups the 64 rotated coordinates into 16 4-tuples in $\mathbb{R}^4$.
   - Encodes each 4-tuple into 1 byte (`0..255`) using either:
     - **`chargedbits_v2_pure_hurwitz`:** Pure algebraic 256-point union of closed Hurwitz integer quaternion orbits $\mathcal{H} = \mathbb{Z}^4 \cup (\mathbb{Z}+\frac{1}{2})^4$ (24 norm-1 + 24 norm-2 + 96 norm-3 + 16 norm-4 corners + 96 norm-5 half-integer) scaled by a single frozen constant $\alpha = 1.1422382165$ (zero Lloyd-Max refinement; `<1e-7` MSE difference vs recomputed `1.1422136004`).
     - **`chargedbits_v2_dualaxis`:** The same 256-point Hurwitz lattice refined by Lloyd-Max exclusively on synthetic isotropic $\mathcal{N}(0, I_4)$ (zero LLM or WikiText data; SHA-256 tamper-checked `codebook_hurwitz4d.npy`).
   - **Verified Out-of-Sample $\mathcal{N}(0, 1)$ 2-bit Per-Coordinate MSE (1M fresh draws vs exact analytical 1D):**
     - Exact analytical 1D Lloyd-Max (`LLOYD_MAX_1D_2BIT`, verified via `scipy.integrate.quad`): **`0.11748`**
     - 2D 16-state VQ: `0.10972` (`-6.6%`)
     - Pure Algebraic Hurwitz-256 (`enumerate_hurwitz_256_pure()`): **`0.10497`** (`-10.6%`)
     - Hurwitz-Seeded 4D-VQ (`codebook_hurwitz4d.npy`): **`0.09721`** out-of-sample (`-17.25%` vs exact analytical 1D Lloyd-Max; `0.09597` in-sample on generation draws).
   - **Important Empirical Finding Across Scales:** On real `Qwen2.5` WikiText-2 PPL, the pure algebraic Hurwitz lattice (`chargedbits_v2_pure_hurwitz`, zero VQ refinement) actually **outperforms** the Gaussian-refined VQ (`chargedbits_v2_dualaxis`) on `0.5B` (`18.02` vs `18.68`) and `1.5B` (`11.54` vs `11.62`), while `dualaxis` wins on `3B` (`9.99` vs `10.12`). Because real finite-block rotated LLM activations have slightly wider radial tails than ideal $\mathcal{N}(0, I_4)$, the norm-5 Hurwitz outer shell covers extreme 4-tuples more faithfully on smaller models. Both variants are therefore evaluated across all 3 suites.
   - Each `uint8` code byte passes through the reversible 4-bit Toffoli/CNOT bijection $\Gamma = \gamma \otimes \gamma \in S_{256}$ (`ht(graph γ) = 0`, exact Shannon entropy conservation $\Delta H = 0.000000$ bits).
4. **Shape-Gain Orthogonal Scale Projection ($\xi \in \mathrm{FP16}$, 2 bytes):**
   - Computes $\xi = \langle z, \hat{c} \rangle / \|\hat{c}\|_2^2$ with 2-step alternating refinement, guaranteeing $\langle z - \xi\hat{c}, \xi\hat{c} \rangle = 0$ prior to IEEE-754 FP16 rounding (zero inner-product shrinkage bias). This is a classical Euclidean shape-gain VQ orthogonal projection conceptually inspired by (not a literal theorem instantiation of) `ChargeProjections.lean`'s oblique projector `W.proj`.
5. **Static $O(1)$ Lookup Tables:** Shared read-only per-device constants occupy `20,992 B` (`20.5 KiB`) fundamental for `chargedbits_v2_dualaxis` (`M_64` 16 KiB + `cb_vq` 4 KiB + `LUT_8BIT`/`INV_LUT_8BIT` 512 B; `52,816 B` = `51.58 KiB` for all cached method assets combined), strictly $O(1)$ across sequence length, layers, heads, and batch size.

## Honest Mathematical Attribution

- **Unconditional Level-1 origin:** Derived from `GaussianModel/Foundations/ChargedBits/` and `Statement/Poisson.lean` (Hurwitz quaternions); requires ZERO assumptions about Global Langlands reciprocity or $H_0$, and does NOT originate from Geometric Langlands.
- **Causal attribution of gains:** The empirical accuracy win is driven by (1) dual-axis alignment + block mean centering ($\mu$) combined with KIVI's streaming local buffer ($R=64$; note pure $R=0$ per-token quantization collapses across all 2-bit methods on Qwen2.5), (2) coprime-signed orthogonal mixing ($M_{64}$) enforcing sub-Gaussian kurtosis $\le 3$, (3) 4D Hurwitz-lattice sphere-packing gain (`-10.6%` pure algebraic / `-17.25%` 4D-VQ vs exact 1D Lloyd-Max), and (4) unbiased Euclidean shape-gain scale projection ($\xi$). The reversible 4-bit Toffoli/CNOT bijection $\gamma \in S_{16}$ is an exact entropy-preserving ($\Delta H = 0$), zero-height algebraic isomorphism on codebook indices, not itself a source of MSE reduction.

## Supersede-When

Supersede this ADR if a strictly calibration-free, hardware-native quantizer at the exact same `<= 2.500 bpw` physical budget achieves `>= 1.5x` lower end-to-end WikiText-2 PPL degradation on `Qwen2.5-3B-Instruct` without increasing residual FP16 overhead or breaking causal invariance.
