# ChargedBits-v2 (Hurwitz-4D) Physical KV-Cache Compression on `Qwen2.5-Instruct`

Unconditional, zero-shot, byte-exact **`2.500 bits/element` (`6.40x` RAM reduction vs. FP16)** KV-cache compression benchmark across the `Qwen/Qwen2.5-Instruct` scaling curve (`0.5B`, `1.5B`, `3B`) on Apple Silicon (`MPS`, `float16`), evaluated against canonical same-budget baselines (`Group-INT2`, true Lloyd-Max `Group-NF2`, ICML 2024 `KIVI-2bit`, and legacy `ChargedBits-v0`).

---

## 1. Mathematical Provenance & Honest Attribution

- **Unconditional Level-1 Origin (Zero $H_0$ Dependence):** Inspired by the Level-1 constructive scaffolding of `constantterm/gln` (`GaussianModel/Foundations/ChargedBits/Defs.lean`, `Charge.lean`, `ChargeProjections.lean`, and `Statement/Poisson.lean` Hurwitz integer quaternions $\mathcal{H} = \mathbb{Z}^4 \cup (\mathbb{Z}+\frac{1}{2})^4$). It is **100% unconditional today**, independent of Global Langlands reciprocity ($H_0$), and does **not** originate from Geometric Langlands.
- **Supersede-When Evolution (`ADR-0001`):** Stage-Gate 1 probing on real 24-layer `Qwen/Qwen2.5-0.5B-Instruct` post-RoPE KV tensors showed that legacy per-token `ChargedBits-v0` lost to `KIVI-2bit` by `3.84x` on Keys (`0.1809` vs `0.0471` rel-MSE) due to Qwen2.5's learned `k_proj` channel DC biases (`mean/std = 4.70` in Layer 0). `ChargedBits-v2` supersedes v0 (cutting real Key MSE `7.30x` vs v0 and `1.90x` vs `KIVI-2bit`; Value MSE `3.21x` vs `KIVI-2bit`) at the exact same `2.500 bpw` physical budget (`20 bytes / 64 elements`):
  1. **Dual-Axis Equipotential Centering ($\mu \in \mathrm{FP16}$, `2 B`):** Per-channel Keys (`G=64` along tokens) and per-token Values (`G=64` along `head_dim`), subtracting block mean $\mu$ before rotation.
  2. **Zero-Parameter Incoherent Orthogonal Mixing ($M_{64} = H_{64}\,D_s\,P_{\text{move\_q}}$):** Production applies normalized Walsh-Hadamard $H_{64}$ composed with coprime wire permutation `move_q` ($\gcd(37,64)=1$) and deterministic balanced SplitMix64 Rademacher signs $D_s$ ($M_{64}^T M_{64} = I_{64}$), eliminating RoPE sinusoidal resonance and driving block kurtosis from `4–10+` down to `2.67–2.90 <= 3.0` (`HasKurtosisBound`).
  3. **4D Hurwitz-Lattice 256-State Quantization (`16 B uint8` = `2.000 bpw`):** Maps 16 4-tuples per 64-element block to 1 byte each using either:
     - **`chargedbits_v2_pure_hurwitz`:** Pure algebraic 256-point union of closed Hurwitz quaternion orbits (`24` norm-1 + `24` norm-2 + `96` norm-3 + `16` norm-4 corners + `96` norm-5 half-integer) with 1 analytical scalar (`α = 1.1422382165`), **zero VQ training** (`0.10497` out-of-sample $\mathcal{N}(0,I_4)$ MSE vs exact analytical 1D Lloyd-Max `0.11748`, `-10.6%`).
     - **`chargedbits_v2_dualaxis`:** The same 256-point Hurwitz lattice refined via Lloyd-Max exclusively on synthetic isotropic $\mathcal{N}(0, I_4)$ (**zero LLM or WikiText data**, `0.09721` out-of-sample 1M-draw MSE, **`-17.25%`** vs exact 1D Lloyd-Max).
     - Each code byte passes through the reversible 4-bit Toffoli/CNOT nibble bijection $\Gamma = \gamma \otimes \gamma \in S_{256}$ (`ht(graph γ) = 0`, exact Shannon entropy conservation $|\Delta H| < 10^{-14}$ bits). *(Attribution note: $\Gamma$ is an exact entropy-preserving algebraic isomorphism on code indices and does not itself reduce MSE; distortion reduction comes from dual-axis centering, orthogonal mixing, 4D Hurwitz sphere packing, and shape-gain scaling.)*
  4. **Euclidean Shape-Gain Scale Projection ($\xi \in \mathrm{FP16}$, `2 B`):** 2-step alternating orthogonal projection $\xi = \langle z, \hat{c}\rangle / \|\hat{c}\|_2^2$ (conceptually inspired by `W.proj`, guaranteeing $\langle z - \xi\hat{c}, \xi\hat{c}\rangle = 0$ prior to FP16 cast).

---

## 2. Physical Byte Budget & Provenance

- **Per-Block KV Storage (Every Compressed Method):** Exact **`20 bytes / 64 elements` = `2.500 bpw` (`6.40x` vs FP16)** stored solely in `torch.uint8` (`codes_u8`) + `torch.float16` (`meta_fp16`), audited by both `audit_storage_bytes()` and recursive Python object-graph traversal `inspect_live_tensors()` (enforcing `untyped_storage().nbytes() == numel() * element_size()`, zero hidden `float32`/`float64`/`np.ndarray`/`bytes` buffers, and bit-exact `to_raw_bytes() -> from_raw_bytes()` serialization).
- **Static $O(1)$ Read-Only Constants:** Shared per-device lookup tables (invariant to sequence length, layers, heads, and batch size) total **`20,992 B` (`20.5 KiB`)** fundamental for `chargedbits_v2_dualaxis` (`M_64` 16 KiB + `cb_vq` 4 KiB + `LUT_8BIT`/`INV_LUT_8BIT` 512 B; `52,816 B` = `51.58 KiB` for all cached method assets combined).
- **Codebook Integrity (`codebook_hurwitz4d.npy`):**
  - `.npy` file SHA-256: `374781e338393423f6ff5f398449dda7538680ad0f1b1c453b9eddd0032bb1c2`
  - Raw `float64[256, 4]` buffer SHA-256: `d3566f04a8be0092da31774ee56c6ee6fa60871d45c22b26c0bbb3bf7692ded1`
- **Audited Results Artifact:** [`results/benchmark_results_audited.json`](results/benchmark_results_audited.json) (pinned to commit `76680bb5f1966f6ebf795deb0563cd0de4c24e65`, Apple M4 24 GB Unified Memory, `torch 2.16.0`, `transformers 5.27.1`).

---

## 3. Audited Scaling Curve Results (`Qwen/Qwen2.5-Instruct`)

### Suite 1 — WikiText-2 Real English Perplexity (`4 x 1024 = 4,096` Test Tokens, Causal Streaming `R=64`, Exact `2.500 bpw` End-of-Window)

Reported both over full windows (`chunks 0..15`) and strictly over **`chunks 1..15`** (excluding cold-start Chunk 0, which has 0 prior cached tokens).

| Model | Method (All Compressed = `2.500 bpw` / `6.40x`) | Full PPL (`c0..15`) | `ΔPPL` (`c0..15`) | Compressed-Only PPL (`c1..15`) | `ΔPPL` (`c1..15`) | KL vs FP16 (`c1..15`) | Top-1 (`c1..15`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-0.5B** | `fp16` (`16.000 bpw`, `1.00x`) | 15.7441 | +0.0000 | 14.8875 | +0.0000 | 0.0000 | 100.0% |
| | `group_int2` (zero-less sym 4-lvl, G=32) | 18,372.92 | +18,357.17 | 27,833.54 | +27,818.65 | 7.5172 | 2.5% |
| | `group_nf2` (true Lloyd-Max, G=32) | 322.50 | +306.76 | 373.04 | +358.15 | 3.3064 | 21.5% |
| | `chargedbits_v0` (legacy per-token dipole) | 493.75 | +478.01 | 587.60 | +572.71 | 3.7557 | 20.7% |
| | `kivi_2bit` (ICML'24 asym, K-pc/V-pt, G=64) | 24.0111 | +8.2670 | 23.3534 | +8.4659 | 0.4722 | 66.5% |
| | **`chargedbits_v2_pure_hurwitz`** (pure algebraic) | **18.0192** | **+2.2752** | **17.1931** | **+2.3056** | **0.1522** | **82.1%** |
| | **`chargedbits_v2_dualaxis`** (Hurwitz-4D VQ) | 18.6755 | +2.9314 | 17.8619 | +2.9743 | 0.1732 | 79.9% |
| **Qwen2.5-1.5B** | `fp16` (`16.000 bpw`, `1.00x`) | 10.7157 | +0.0000 | 10.1859 | +0.0000 | 0.0000 | 100.0% |
| | `group_int2` (zero-less sym 4-lvl, G=32) | 22,585.29 | +22,574.58 | 35,778.66 | +35,768.48 | 8.1598 | 2.1% |
| | `group_nf2` (true Lloyd-Max, G=32) | 618.35 | +607.64 | 770.46 | +760.28 | 4.3337 | 16.6% |
| | `chargedbits_v0` (legacy per-token dipole) | 44.60 | +33.88 | 46.62 | +36.44 | 1.5632 | 46.5% |
| | `kivi_2bit` (ICML'24 asym, K-pc/V-pt, G=64) | 12.9128 | +2.1971 | 12.4281 | +2.2422 | 0.1992 | 79.1% |
| | **`chargedbits_v2_pure_hurwitz`** (pure algebraic) | **11.5388** | **+0.8231** | **11.0226** | **+0.8367** | **0.0874** | **86.7%** |
| | **`chargedbits_v2_dualaxis`** (Hurwitz-4D VQ) | 11.6183 | +0.9026 | 11.1037 | +0.9178 | 0.0907 | 86.2% |
| **Qwen2.5-3B** | `fp16` (`16.000 bpw`, `1.00x`) | 9.3976 | +0.0000 | 8.8849 | +0.0000 | 0.0000 | 100.0% |
| | `group_int2` (zero-less sym 4-lvl, G=32) | 19,921.72 | +19,912.32 | 31,401.12 | +31,392.24 | 8.3648 | 2.5% |
| | `group_nf2` (true Lloyd-Max, G=32) | 27.78 | +18.38 | 28.23 | +19.35 | 1.2669 | 53.0% |
| | `chargedbits_v0` (legacy per-token dipole) | 13.22 | +3.83 | 12.79 | +3.90 | 0.4148 | 72.9% |
| | `kivi_2bit` (ICML'24 asym, K-pc/V-pt, G=64) | 10.9874 | +1.5898 | 10.4968 | +1.6119 | 0.1719 | 81.3% |
| | `chargedbits_v2_pure_hurwitz` (pure algebraic) | 10.1201 | +0.7224 | 9.6153 | +0.7304 | 0.0906 | **86.9%** |
| | **`chargedbits_v2_dualaxis`** (Hurwitz-4D VQ) | **9.9876** | **+0.5900** | **9.4811** | **+0.5962** | **0.0862** | 86.7% |

*Methodological disclosures (`A04`, `A06`):*
- Track A (`R=0` immediate per-token quantization, zero local FP16 window) collapses across **every** 2-bit method on Qwen2.5 (`chargedbits_v2_pertoken`: `640.1` / `11,278.3` / `2,464.3`), proving both Dual-Axis Key alignment and KIVI's streaming local window (`R=64`) are necessary at `2.500 bpw`.
- `group_int2` implements standard zero-less symmetric 4-level absmax (`{-a, -a/3, +a/3, +a}`, G=32), which inflates Layer 0–1 Key norms (`||K_hat||/||K|| = 1.79`) under Qwen2.5's large channel biases; primary baseline comparisons anchor on `kivi_2bit` and `group_nf2`.
- Notably, the zero-training pure algebraic Hurwitz lattice (`chargedbits_v2_pure_hurwitz`) outperforms Gaussian-refined 4D-VQ (`chargedbits_v2_dualaxis`) on WikiText-2 PPL at `0.5B` (`-22.4%` less ΔPPL) and `1.5B` (`-8.8%` less ΔPPL), while `dualaxis` wins on `3B` (`-18.3%` less ΔPPL).

---

### Suite 2 — Long-Context Exact 6-Digit Passkey Retrieval (`L ∈ {1024, 2048, 4096}` × 5 Depths = 45 Total Trials)

Two-Stage Document-Cache Serving: Stage 1 prefills **only** the `L`-token WikiText-2 haystack + embedded passkey (zero question seen) and immediately compresses **100.0% of the document KV-cache to exact `2.500 bpw` (`6.40x`, `0` residual tokens)**; Stage 2 feeds the question and decodes greedily against that compressed document cache.

| Method (`2.500 bpw` Document Cache) | `0.5B` (15 trials) | `1.5B` (15 trials) | `3B` (15 trials) | **Total (45 trials)** |
|---|---:|---:|---:|---:|
| `fp16` (`16.000 bpw`) | 15/15 (100.0%) | 15/15 (100.0%) | 15/15 (100.0%) | **45/45 (100.0%)** |
| `group_int2` | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/45 (0.0%) |
| `group_nf2` | 0/15 (0.0%) | 0/15 (0.0%) | 0/15 (0.0%) | 0/45 (0.0%) |
| `chargedbits_v0` (legacy) | 0/15 (0.0%) | 0/15 (0.0%) | 12/15 (80.0%) | 12/45 (26.7%) |
| `chargedbits_v2_pertoken` | 0/15 (0.0%) | 10/15 (66.7%) | 14/15 (93.3%) | 24/45 (53.3%) |
| `kivi_2bit` (ICML'24) | 1/15 (6.7%) | 15/15 (100.0%) | 11/15 (73.3%) | 27/45 (60.0%) |
| **`chargedbits_v2_pure_hurwitz`** | 9/15 (60.0%) | **15/15 (100.0%)** | **15/15 (100.0%)** | **39/45 (86.7%)** |
| **`chargedbits_v2_dualaxis`** | **12/15 (80.0%)** | **15/15 (100.0%)** | 14/15 (93.3%) | **41/45 (91.1%)** |

---

### Suite 3 — Side-by-Side Deterministic Greedy Generation (3 English Prompts, `max_new_tokens=192`)

| Model | `kivi_2bit` ROUGE-L / TokEM / Prefix | `chargedbits_v2_pure_hurwitz` ROUGE-L / TokEM / Prefix | **`chargedbits_v2_dualaxis` ROUGE-L / TokEM / Prefix** |
|---|---|---|---|
| **Qwen2.5-0.5B** | 0.2802 / 5.7% / 4.7 tok | 0.4735 / 15.0% / 8.7 tok | **0.6385 / 17.5% / 12.7 tok** |
| **Qwen2.5-1.5B** | 0.4902 / 9.7% / 7.0 tok | 0.5904 / 21.6% / 23.0 tok | **0.6679 / 39.5% / 41.0 tok** |
| **Qwen2.5-3B** | 0.6058 / 22.1% / 22.7 tok | 0.6411 / 17.7% / 15.3 tok | **0.6908 / 34.8% / 27.7 tok** |

*Methodological disclosure (`A01`):* Suite 3 uses KIVI Algorithm 1 streaming (`post_return_flush`, `group_size=64`) uniformly across all compressed methods. On short prompts (`165–248` tokens), Token 0 is produced by the FP16 prefill pass and the trailing `<64`-token residual buffer puts end-of-generation `effective_total_bpw` at `3.865–4.191 bpw` on full 192-token runs, `2.500–5.590 bpw` on natural-EOS completions (up to `6.759 bpw` on early-EOS collapsing baselines), converging asymptotically to `2.500 bpw` (`6.40x`) at long context as proven in Suite 2. On Prompt 2 (`multistep_arithmetic_reasoning`), Qwen2.5's verbose LaTeX steps exceed 192 tokens even in FP16, so Prompt 2 measures multi-step reasoning prefix fidelity against FP16.

---

## 4. Reproducibility & Verification

```bash
# 1. Run 153 formal pytest + Hypothesis property tests (zero warnings)
uv run pytest -v -W error::FutureWarning -W error::UserWarning

# 2. Reproduce full 3-model scaling benchmark on Apple Silicon MPS
HF_HUB_OFFLINE=0 uv run python scripts/run_all_benchmarks.py \
  --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct \
  --out results/benchmark_results_audited.json
```
