# Hurwitz-4D Physical KV-Cache Compression (`ChargedBits-v2`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25843964.svg)](https://doi.org/10.5281/zenodo.25843964)

**[Preprint PDF](paper/hurwitz_4d_kv_cache_preprint.pdf)** · **[Interactive Hugging Face Space (60-Trial Explorer + Live 2.500 bpw Lab)](https://huggingface.co/spaces/redcpp/hurwitz-kv-chargedbits)** · **[Red-Team Audit (`APPROVED`)](audit/RED_TEAM_AUDIT.md)** · **[ADR-0001](docs/decisions/0001-supersede-chargedbits-v2-hurwitz4d.md)**

Unconditional, zero-shot, byte-exact **`2.500 bits/element` (`6.40×` KV-cache memory compression vs. FP16)** across the **`Qwen2.5-Instruct` scaling curve (`0.5B`, `1.5B`, `3B`)** and a cross-architecture **Llama-family control (`HuggingFaceTB/SmolLM2-1.7B-Instruct`, `attention_bias=False`, 32 MHA KV heads)** on Apple Silicon (`MPS`, `float16`).

Evaluated against canonical same-budget (`2.500 bpw`) baselines: **`Group-INT2`**, true Gaussian Lloyd-Max **`Group-NF2`**, **`KIVI-2bit`** (ICML 2024), legacy **`ChargedBits-v0`**, and a controlled **`Hadamard + 1D NF2`** ablation isolating the marginal contribution of the **4D Hurwitz integer quaternion lattice ($D_4$)** on top of orthogonal rotation.

> **Systems & Speed Scope (Up Front):** This repository is a **reference physical-storage implementation** in PyTorch/MPS (`transformers >= 5.27` `CacheLayerMixin`). All historical KV tensors are stored exclusively in real `torch.uint8` + `torch.float16` bytes (`6.40×` smaller at rest; during attention only the 1 active layer temporarily unpacks to FP16, giving `~5.4×` peak KV RAM savings across 36 layers in pure PyTorch). Because it does **not** yet include a fused Metal/MLX or CUDA/Triton `Q @ K_quant^T` kernel, decode throughput (`tok/s`) is slower than FP16 — this benchmark proves **exact physical RAM budget and mathematical/end-to-end LLM fidelity**.

![WikiText-2 Quality Degradation and Hadamard-1D vs. Hurwitz-4D Ablation](assets/ppl_and_ablation.svg)

![Long-Context Exact Passkey Retrieval Across All 4 Models](assets/long_context_retrieval.svg)

---

## 1. Key Findings (Exact `2.500 bpw` = `20 Bytes / 64 Elements` = `6.40×` vs. FP16)

1. **Controlled Ablation Waterfall (`KIVI` → `+Hadamard 1D` → `+4D Hurwitz Lattice`, Zero Extra Bits):**
   - Across **60 total Long-Context Exact Passkey Retrieval trials** (`L ∈ {1024, 2048, 4096}` × 5 depths across all 4 models, with **100.0% of the document KV-cache compressed to `2.500 bpw` before the question is seen**):
     - `Group-INT2` / `Group-NF2`: **`0/60` (`0.0%`)**
     - `KIVI-2bit` (ICML 2024): **`30/60` (`50.0%`)**
     - `+ Hadamard + Centering + W.proj (1D NF2)`: **`41/60` (`68.3%`)** (`+18.3 pts` over KIVI)
     - **`+ 4D Hurwitz Pure Algebraic Lattice (0 VQ training)`**: **`49/60` (`81.7%`)** (`+13.3 pts` on top of Hadamard-1D, `+31.7 pts` over KIVI — including **`15/15` on `Qwen2.5-1.5B` and `15/15` on `Qwen2.5-3B`**)
     - **`+ 4D Hurwitz-Seeded VQ (DualAxis)`**: **`50/60` (`83.3%`)** (`+15.0 pts` on top of Hadamard-1D, `+33.3 pts` over KIVI)
   - On **WikiText-2 Next-Token KL Divergence (`chunks 1..15`)**, `ChargedBits-v2 Pure Hurwitz` beats **both** `KIVI-2bit` (`1.90×–3.10×` lower KL) **and** `Hadamard + 1D NF2` on **4/4 models**. On `Qwen2.5-3B`, `ChargedBits-v2 DualAxis` cuts `ΔPPL` by **`2.70×` vs. `KIVI-2bit`** (`+0.596` vs. `+1.612`) and **`-32.0%` further on top of `Hadamard + 1D NF2`** (`+0.596` vs. `+0.877`).
2. **Cross-Architecture Validation (`SmolLM2-1.7B-Instruct`, Llama Architecture, `attention_bias=False`, 32 MHA KV Heads):**
   - At `L = 4096`, `SmolLM2-1.7B`'s FP16 KV-cache is **`805.3 MB`** → compressed physically to **`125.8 MB`** (`6.40×`).
   - On WikiText-2 `c1..15`: `KIVI-2bit` `ΔPPL = +2.55` (`KL 0.292`) → `Hadamard + 1D NF2` `+1.22` (`KL 0.146`) → **`ChargedBits-v2 DualAxis` `+1.08` (`KL 0.126`)**.
   - On 1K–4K Passkey Retrieval: `KIVI-2bit` `3/15` (`20.0%`) → `Hadamard + 1D NF2` `5/15` (`33.3%`) → **`ChargedBits-v2 Pure Hurwitz` `10/15` (`66.7%`)** & **`ChargedBits-v2 PerToken` `15/15` (`100.0%`!)** — demonstrating that without Qwen's large `k_proj` bias, even zero-residual per-token Hurwitz-4D survives Track A (`R=0` PPL `20.54` vs. `15,447` / `112,722` for INT2/NF2) and achieves perfect retrieval.

---

## 2. Mathematical Provenance & Honest Attribution

- **Unconditional Level-1 Origin (Zero $H_0$ Dependence):** Inspired by the Level-1 constructive scaffolding in `constantterm/gln` (`GaussianModel/Foundations/ChargedBits/Defs.lean`, `Charge.lean`, `ChargeProjections.lean`, and `Statement/Poisson.lean` Hurwitz integer quaternions $\mathcal{H} = \mathbb{Z}^4 \cup (\mathbb{Z}+\frac{1}{2})^4$). It is **100% unconditional today**, does not depend on Global Langlands reciprocity ($H_0$), and does **not** originate from Geometric Langlands.
- **How `ChargedBits-v2` Works (`ADR-0001`):** Stage-Gate 1 probing on real `Qwen2.5-0.5B` layers revealed that the initial 2D dipole prototype (`ChargedBits-v0`) lost `3.84×` in Key MSE to `KIVI-2bit` due to Qwen2.5's persistent channel DC biases (`|mean|/std = 4.70` in Layer 0). `ChargedBits-v2` supersedes v0 at the exact same `2.500 bpw` budget (`20 B / 64 elements`):
  1. **Dual-Axis Equipotential Centering ($\mu \in \mathrm{FP16}$, `2 B`):** Per-channel Keys (`G=64` along tokens) and per-token Values (`G=64` along `head_dim`), removing channel DC bias.
  2. **Zero-Parameter Incoherent Orthogonal Mixing ($M_{64} = H_{64}\,D_s\,P_{\text{move\_q}}$):** Normalized Walsh-Hadamard $H_{64}$ composed with coprime wire permutation `move_q` ($\gcd(37,64)=1$) and deterministic balanced SplitMix64 signs $D_s$ ($M_{64}^T M_{64} = I_{64}$), eliminating RoPE sinusoidal resonance and driving empirical block kurtosis from `4–10+` down to `2.67–2.90 <= 3.0`.
  3. **4D Hurwitz-Lattice 256-State Quantization (`16 B uint8` = `2.000 bpw`):** Encodes 16 4-tuples per 64-element block into 1 byte each using either:
     - **`chargedbits_v2_pure_hurwitz`:** Pure algebraic 256-point union of five $B_4$-invariant Hurwitz quaternion shells/sub-shells (`24` norm-1 + `24` norm-2 + `96` norm-3 + `16` norm-4 corners + `96` norm-5 half-integer) with 1 frozen analytical scalar (`α = 1.1422382165`), **zero VQ training** (`0.10497` out-of-sample $\mathcal{N}(0,I_4)$ MSE vs. exact analytical 1D Lloyd-Max `0.11748`, `-10.6%`).
     - **`chargedbits_v2_dualaxis`:** Same 256-point Hurwitz lattice refined via Lloyd-Max exclusively on synthetic isotropic $\mathcal{N}(0, I_4)$ (**zero LLM or WikiText data**, `0.09721` out-of-sample 1M-draw MSE, **`-17.25%`** vs. exact 1D Lloyd-Max).
     - Each `uint8` byte passes through the reversible 4-bit Toffoli/CNOT nibble bijection $\Gamma = \gamma \otimes \gamma \in S_{256}$ (`ht(graph γ) = 0`, Shannon entropy drift $|\Delta H| < 10^{-14}$ bits). *(Honest attribution: $\Gamma$ is an exact entropy-preserving algebraic isomorphism on code indices and does not itself reduce MSE; accuracy gains come from dual-axis centering, orthogonal mixing, 4D Hurwitz sphere packing, and shape-gain scaling.)*
  4. **Euclidean Shape-Gain Scale Projection ($\xi \in \mathrm{FP16}$, `2 B`):** 2-step alternating orthogonal projection $\xi = \langle z, \hat{c}\rangle / \|\hat{c}\|_2^2$ (conceptually inspired by `W.proj`, guaranteeing $\langle z - \xi\hat{c}, \xi\hat{c}\rangle = 0$ prior to FP16 rounding).

---

## 3. Physical Byte Budget & Provenance

- **Per-Block KV Storage (Every Compressed Method):** Exact **`20 bytes / 64 elements` = `2.500 bpw` (`6.40×` vs. FP16)** stored strictly in `torch.uint8` (`codes_u8`) + `torch.float16` (`meta_fp16`), enforced by `audit_storage_bytes()` and recursive Python object-graph traversal `inspect_live_tensors()` (verifying `untyped_storage().nbytes() == numel() * element_size()`, zero hidden `float32`/`float64`/`np.ndarray`/`bytes` buffers, and bit-exact `to_raw_bytes() -> from_raw_bytes()` serialization).
- **Static $O(1)$ Read-Only Constants:** Shared per-device lookup tables (invariant to sequence length, layers, heads, and batch size) occupy **`20,992 B` (`20.5 KiB`)** fundamental for `chargedbits_v2_dualaxis` (`M_64` 16 KiB + `cb_vq` 4 KiB + `LUT_8BIT`/`INV_LUT_8BIT` 512 B; `52,816 B` = `51.58 KiB` for all cached method assets combined).
- **Codebook SHA-256 (`codebook_hurwitz4d.npy`):**
  - `.npy` file SHA-256: `374781e338393423f6ff5f398449dda7538680ad0f1b1c453b9eddd0032bb1c2`
  - Raw `float64[256, 4]` buffer SHA-256: `d3566f04a8be0092da31774ee56c6ee6fa60871d45c22b26c0bbb3bf7692ded1`
- **Audited Canonical JSON:** [`results/benchmark_results_audited.json`](results/benchmark_results_audited.json) (Apple M4 24 GB Unified Memory, `torch 2.16.0`, `transformers 5.27.1`).
- **Independent Cold Red-Team Audit:** [`audit/RED_TEAM_AUDIT.md`](audit/RED_TEAM_AUDIT.md) & [`audit/findings.json`](audit/findings.json) — Final Verdict: **`APPROVED`** (`0` open blocking, `0` open major findings).

---

## 4. Complete Audited Results Across 4 Models (`Qwen2.5` + `SmolLM2-1.7B`)

### Suite 1 — WikiText-2 Real English Perplexity (`4 × 1024 = 4,096` Test Tokens, Causal Streaming `R=64`, Exact `2.500 bpw` End-of-Window)

| Model | Method (All Compressed = `2.500 bpw` / `6.40×`) | Full PPL (`c0..15`) | `ΔPPL` (`c0..15`) | Compressed PPL (`c1..15`) | `ΔPPL` (`c1..15`) | KL vs. FP16 (`c1..15`) | Top-1 (`c1..15`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-0.5B** (`H_kv=2`, bias) | `fp16` (`16.000 bpw`, `1.00×`) | 15.7441 | +0.0000 | 14.8875 | +0.0000 | 0.0000 | 100.0% |
| | `group_int2` (zero-less sym 4-lvl, G=32) | 18,372.92 | +18,357.17 | 27,833.54 | +27,818.65 | 7.5172 | 2.5% |
| | `group_nf2` (true Lloyd-Max, G=32) | 322.50 | +306.76 | 373.04 | +358.15 | 3.3064 | 21.5% |
| | `chargedbits_v0` (legacy dipole) | 493.75 | +478.01 | 587.60 | +572.71 | 3.7557 | 20.7% |
| | `kivi_2bit` (ICML'24 asym, K-pc/V-pt, G=64) | 24.0111 | +8.2670 | 23.3534 | +8.4659 | 0.4722 | 66.5% |
| | `hadamard_1d_nf2_dualaxis` (1D ablation) | **17.9749** | **+2.2308** | **17.1480** | **+2.2605** | 0.1596 | 81.7% |
| | **`chargedbits_v2_pure_hurwitz`** (0 VQ) | 18.0192 | +2.2752 | 17.1931 | +2.3056 | **0.1522** | **82.1%** |
| | `chargedbits_v2_dualaxis` (Hurwitz-4D VQ) | 18.6755 | +2.9314 | 17.8619 | +2.9743 | 0.1732 | 79.9% |
| **Qwen2.5-1.5B** (`H_kv=2`, bias) | `fp16` (`16.000 bpw`, `1.00×`) | 10.7157 | +0.0000 | 10.1859 | +0.0000 | 0.0000 | 100.0% |
| | `group_int2` (zero-less sym 4-lvl, G=32) | 22,585.29 | +22,574.58 | 35,778.66 | +35,768.48 | 8.1598 | 2.1% |
| | `group_nf2` (true Lloyd-Max, G=32) | 618.35 | +607.64 | 770.46 | +760.28 | 4.3337 | 16.6% |
| | `chargedbits_v0` (legacy dipole) | 44.60 | +33.88 | 46.62 | +36.44 | 1.5632 | 46.5% |
| | `kivi_2bit` (ICML'24 asym, K-pc/V-pt, G=64) | 12.9128 | +2.1971 | 12.4281 | +2.2422 | 0.1992 | 79.1% |
| | `hadamard_1d_nf2_dualaxis` (1D ablation) | 11.7057 | +0.9900 | 11.1928 | +1.0069 | 0.0969 | 86.2% |
| | **`chargedbits_v2_pure_hurwitz`** (0 VQ) | **11.5388** | **+0.8231** | **11.0226** | **+0.8367** | **0.0874** | **86.7%** |
| | `chargedbits_v2_dualaxis` (Hurwitz-4D VQ) | 11.6183 | +0.9026 | 11.1037 | +0.9178 | 0.0907 | 86.2% |
| **Qwen2.5-3B** (`H_kv=2`, bias) | `fp16` (`16.000 bpw`, `1.00×`) | 9.3976 | +0.0000 | 8.8849 | +0.0000 | 0.0000 | 100.0% |
| | `group_int2` (zero-less sym 4-lvl, G=32) | 19,921.72 | +19,912.32 | 31,401.12 | +31,392.24 | 8.3648 | 2.5% |
| | `group_nf2` (true Lloyd-Max, G=32) | 27.78 | +18.38 | 28.23 | +19.35 | 1.2669 | 53.0% |
| | `chargedbits_v0` (legacy dipole) | 13.22 | +3.83 | 12.79 | +3.90 | 0.4148 | 72.9% |
| | `kivi_2bit` (ICML'24 asym, K-pc/V-pt, G=64) | 10.9874 | +1.5898 | 10.4968 | +1.6119 | 0.1719 | 81.3% |
| | `hadamard_1d_nf2_dualaxis` (1D ablation) | 10.2647 | +0.8670 | 9.7619 | +0.8771 | 0.1146 | 84.6% |
| | `chargedbits_v2_pure_hurwitz` (0 VQ) | 10.1201 | +0.7224 | 9.6153 | +0.7304 | 0.0906 | **86.9%** |
| | **`chargedbits_v2_dualaxis`** (Hurwitz-4D VQ) | **9.9876** | **+0.5900** | **9.4811** | **+0.5962** | **0.0862** | 86.7% |
| **SmolLM2-1.7B** (`llama`, `H_kv=32`, no bias) | `fp16` (`16.000 bpw`, `1.00×`) | 9.8522 | +0.0000 | 9.1420 | +0.0000 | 0.0000 | 100.0% |
| | `group_int2` (zero-less sym 4-lvl, G=32) | 690.42 | +680.57 | 850.73 | +841.59 | 4.6265 | 10.7% |
| | `group_nf2` (true Lloyd-Max, G=32) | 23,133.84 | +23,123.99 | 36,033.45 | +36,024.31 | 8.3717 | 13.1% |
| | `chargedbits_v0` (legacy dipole) | 17.82 | +7.97 | 17.20 | +8.06 | 0.6674 | 64.7% |
| | `kivi_2bit` (ICML'24 asym, K-pc/V-pt, G=64) | 12.4094 | +2.5572 | 11.6936 | +2.5516 | 0.2921 | 75.5% |
| | `hadamard_1d_nf2_dualaxis` (1D ablation) | 11.0814 | +1.2293 | 10.3636 | +1.2217 | 0.1457 | 82.5% |
| | `chargedbits_v2_pertoken` (per-token 4D) | 10.9486 | +1.0965 | 10.2312 | +1.0892 | 0.1273 | 84.1% |
| | `chargedbits_v2_pure_hurwitz` (0 VQ) | 10.9752 | +1.1230 | 10.2577 | +1.1157 | 0.1272 | 84.4% |
| | **`chargedbits_v2_dualaxis`** (Hurwitz-4D VQ) | **10.9360** | **+1.0838** | **10.2186** | **+1.0766** | **0.1257** | **84.7%** |

*Methodological disclosures:*
- On biased Qwen2.5 models, Track A (`R=0` immediate per-token compression, zero local FP16 window) collapses across all 2-bit methods (`chargedbits_v2_pertoken`: `640.1` / `11,278.3` / `2,464.3`), proving both Dual-Axis Key alignment and KIVI's streaming local window (`R=64`) are required at `2.500 bpw`. By contrast, on bias-free Llama-family `SmolLM2-1.7B`, Track A (`R=0`) `chargedbits_v2_pertoken` remains coherent at `20.54` PPL (vs. `15,447` INT2 / `112,722` NF2).
- `group_int2` implements standard zero-less symmetric 4-level absmax (`{-a, -a/3, +a/3, +a}`, G=32), verified bug-free; primary baseline comparisons anchor on `kivi_2bit`, `hadamard_1d_nf2_dualaxis`, and `group_nf2`.

---

### Suite 2 — Long-Context Exact 6-Digit Passkey Retrieval (`L ∈ {1024, 2048, 4096}` × 5 Depths = 60 Total Trials)

Two-Stage Document-Cache Serving: Stage 1 prefills **only** the `L`-token WikiText-2 haystack + embedded 6-digit passkey (no question seen yet) and immediately compresses **100.0% of the document KV-cache to exact `2.500 bpw` (`6.40×`, `0` residual tokens)**; Stage 2 feeds the question and decodes greedily against that compressed cache.

| Method (`2.500 bpw` Document Cache) | `Qwen2.5-0.5B` | `Qwen2.5-1.5B` | `Qwen2.5-3B` | `SmolLM2-1.7B` (Llama) | **All 4 Models (60 trials)** |
|---|---:|---:|---:|---:|---:|
| `fp16` (`16.000 bpw`) | 15/15 (100%) | 15/15 (100%) | 15/15 (100%) | 15/15 (100%) | **60/60 (100.0%)** |
| `group_int2` / `group_nf2` | 0/15 | 0/15 | 0/15 | 0/15 | 0/60 (0.0%) |
| `chargedbits_v0` (legacy) | 0/15 (0.0%) | 0/15 (0.0%) | 12/15 (80.0%) | 0/15 (0.0%) | 12/60 (20.0%) |
| `kivi_2bit` (ICML'24) | 1/15 (6.7%) | 15/15 (100%) | 11/15 (73.3%) | 3/15 (20.0%) | 30/60 (50.0%) |
| `hadamard_1d_nf2_dualaxis` (1D ablation) | 8/15 (53.3%) | 14/15 (93.3%) | 14/15 (93.3%) | 5/15 (33.3%) | 41/60 (68.3%) |
| `chargedbits_v2_pertoken` (per-token 4D) | 0/15 (0.0%) | 10/15 (66.7%) | 14/15 (93.3%) | **15/15 (100%)** | 39/60 (65.0%) |
| **`chargedbits_v2_pure_hurwitz`** (0 VQ) | 9/15 (60.0%) | **15/15 (100%)** | **15/15 (100%)** | 10/15 (66.7%) | **49/60 (81.7%)** |
| **`chargedbits_v2_dualaxis`** (Hurwitz-4D VQ) | **12/15 (80.0%)** | **15/15 (100%)** | 14/15 (93.3%) | 9/15 (60.0%) | **50/60 (83.3%)** |

---

### Suite 3 — Side-by-Side Deterministic Greedy Generation (3 English Prompts, `max_new_tokens=192`)

| Model | `kivi_2bit` ROUGE-L / TokEM | `hadamard_1d_nf2` ROUGE-L / TokEM | `chargedbits_v2_pure_hurwitz` ROUGE-L / TokEM | `chargedbits_v2_dualaxis` ROUGE-L / TokEM |
|---|---|---|---|---|
| **Qwen2.5-0.5B** | 0.2802 / 5.7% | 0.5466 / 13.9% | 0.4735 / 15.0% | **0.6385 / 17.5%** |
| **Qwen2.5-1.5B** | 0.4902 / 9.7% | 0.5025 / 17.0% | 0.5904 / 21.6% | **0.6679 / 39.5%** |
| **Qwen2.5-3B** | 0.6058 / 22.1% | **0.7421** / 25.3% | 0.6411 / 17.7% | 0.6908 / **34.8%** |
| **SmolLM2-1.7B** | 0.5288 / 10.4% | **0.6314** / 16.2% | 0.5748 / **36.0%** (prefix `51.7` tok) | 0.5109 / 19.9% |

*Methodological disclosure:* Suite 3 uses KIVI Algorithm 1 streaming (`post_return_flush`, `group_size=64`) uniformly across all compressed methods. On short prompts (`165–249` tokens), Token 0 is produced by the FP16 prefill pass and the trailing `<64`-token residual buffer puts end-of-generation `effective_total_bpw` at `3.865–4.449 bpw` on full 192-token runs (`3.865–4.191 bpw` on `Qwen2.5`) and `2.500–5.590 bpw` on natural-EOS completions (up to `6.759 bpw` on early-EOS collapsing baselines), converging asymptotically to `2.500 bpw` (`6.40×`) at long context as verified in Suite 2.

---

## 5. Reproducibility

```bash
# 1. Run all 167 formal pytest + Hypothesis property tests (zero warnings)
uv run pytest -v -W error::FutureWarning -W error::UserWarning

# 2. Reproduce Qwen2.5 scaling curve (0.5B -> 1.5B -> 3B) on Apple Silicon MPS / CUDA / CPU
uv run python scripts/run_all_benchmarks.py \
  --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct \
  --out results/benchmark_results_audited.json

# 3. Reproduce cross-architecture SmolLM2-1.7B (Llama) benchmark
uv run python scripts/run_ablation_and_cross_arch.py --stage smollm2

# 4. Regenerate all SVG charts directly from the audited JSON
uv run python scripts/generate_charts.py

# 5. Regenerate preprint vector PDF figures directly from the audited JSON
python3 paper/generate_figures.py
```

## Citation

If you use this software, audited benchmarks, or the standalone preprint ([`paper/hurwitz_4d_kv_cache_preprint.pdf`](paper/hurwitz_4d_kv_cache_preprint.pdf), also mirrored at [`diegosaid.com/papers/hurwitz-4d-kv-cache-2026.pdf`](https://diegosaid.com/papers/hurwitz-4d-kv-cache-2026.pdf)), please cite via [`CITATION.cff`](CITATION.cff) or the following BibTeX entry:

```bibtex
@misc{anaya2026hurwitz4dkv,
  author       = {Anaya-Mancilla, Diego Said},
  title        = {Hurwitz-4D Quaternion Lattice Physical KV-Cache Compression at Exact 2.500 Bits per Element},
  year         = {2026},
  month        = dec,
  doi          = {10.5281/zenodo.25843964},
  url          = {https://doi.org/10.5281/zenodo.25843964},
  howpublished = {Preprint (\url{https://diegosaid.com/papers/hurwitz-4d-kv-cache-2026.pdf}) and MIT-licensed software repository, \url{https://github.com/redcpp/hurwitz-kv-chargedbits}}
}
```

## License

MIT License — Copyright (c) 2026 Diego Said Anaya-Mancilla ([diegosaid.com](https://diegosaid.com)).
