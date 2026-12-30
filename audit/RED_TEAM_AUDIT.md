# Adversarial Red-Team Audit — `hurwitz-kv-chargedbits` (ChargedBits-v2 Hurwitz-4D)

- **Audited Repository:** `redcpp/hurwitz-kv-chargedbits`
- **Auditor Role:** Independent Cold Red-Team Auditor (`Builders != Breakers`, Big-Four / ICML reviewer standard)
- **Dates:** Round 1 (`2026-12-29`) · Round 2 Remediation Verification (`2026-12-30`, commit `76680bb5f1966f6ebf795deb0563cd0de4c24e65`)
- **Verification Environment:** macOS arm64 (Apple M4, 24 GB Unified Memory, MPS), Python 3.12.15, PyTorch 2.16.0, Transformers 5.27.1, `pytest` 9.2.0
- **Audit Scope:** Read-only inspection and independent attack scripts over `src/`, `tests/`, `scripts/`, `docs/`, `README.md`, and `results/`; findings recorded in `audit/RED_TEAM_AUDIT.md` and `audit/findings.json`.

---

## Global Verdict (Post-Round 2)

> ### **FINAL VERDICT: `APPROVED`**
>
> **0 open blocking findings · 0 open major findings.**
>
> All **8 Round-1 findings (`A01`–`A08`) were independently verified closed** via direct re-execution of adversarial attacks, strict `pytest` execution treating warnings as errors (`153/153 passed`, `0` warnings; expanded further after adding the `hadamard_1d_nf2_dualaxis` ablation), full from-scratch arithmetic recalculation of `results/benchmark_results_audited.json` (exact checkpoint parity), and digit-by-digit cross-checking of `README.md` and `ADR-0001`.
>
> One minor cosmetic wording item logged in Round 2 (`A09`: tightening the Suite 3 short-prompt effective-bpw prose range in `README.md`) was immediately corrected in the final release commit.

### Findings Summary (Round 1 vs. Post-Remediation)

| Severity | Round 1 Detected | Closed in Round 2 | Open | IDs |
|---|---:|---:|---:|---|
| **`blocking`** | 0 | 0 | **0** | — |
| **`major`** | 4 (`A01`–`A04`) | 4 (`A01`–`A04`) | **0** | — |
| **`minor`** | 4 (`A05`–`A08`) + 1 (`A09`) | 5 (`A05`–`A09`) | **0** | — |
| **Total** | **9** | **9** | **0** | — |

---

## Remediation Verification Matrix

| ID | Severity | Status | Independent Verification Executed |
|---|---|---|---|
| **`A01`** | `major` | **CLOSED** | Verified `max_new_tokens=192`, explicit `methodology_disclosure` (`token_0_from_fp16_prefill=true`, `compressed_block_bpw=2.5`) across all models, explicit disclosure in `README.md` (including Prompt 2 exceeding 192 tokens even in FP16), `0` metric recalculation errors, and `storage_exact_match=True` on 100% of runs. |
| **`A02`** | `major` | **CLOSED** | `chargedbits_v2_pure_hurwitz` added, audited, and recalculated with `0` errors across all 3 suites and all 3 `Qwen2.5` scales (`39/45 = 86.7%` retrieval including `15/15 = 100.0%` on `1.5B` and `3B` with `0` false positives; beats `kivi_2bit` on generation ROUGE-L at every scale). Both `README.md` and `ADR-0001` openly report its Track B PPL advantage over `dualaxis` on `0.5B` (`-22.4%` ΔPPL) and `1.5B` (`-8.8%` ΔPPL). |
| **`A03`** | `major` | **CLOSED** | Re-ran `B=1, H=1` (MQA) `L=65 -> res=1` storage-aliasing attack: `K=128/128 B`, `V=128/128 B`, `storage_exact_match=True`, `passed=True` (fixed via `.clone()` in `kv_cache.py`). Re-ran **8 adversarial injection attacks** against `inspect_live_tensors()` (`np.ndarray`, `bytes(65536)`, `bytearray(1024)`, `memoryview`, `array.array('f')`, aliased `H=1` view in `k_residual`, nested `np.ndarray` in `dict`, `bytes(1)`): **8/8 caught with `AssertionError`**. 100% of `live_tensor_audit` entries satisfy `total_walked_bytes == total_untyped_storage_bytes == total_stored_bytes`. |
| **`A04`** | `major` | **CLOSED** | Independently recalculated `compressed_chunks_only` (`chunks 1..15`, `3,836` predicted tokens/model) from raw window metrics across all models, tracks, and methods: **0 discrepancies**. `README.md` tabulates `c0..15` and `c1..15` side by side and explicitly discloses Track A (`R=0`) collapse across all 2-bit methods. |
| **`A05`** | `minor` | **CLOSED** | `environment.static_o1_constants_bytes` (`20,992 B` fundamental / `52,816 B` all cached assets) matches live `_DeviceAssets` byte-for-byte; `environment.codebook_sha256` records both exact digests (`.npy` `374781e3...` and raw `float64` buffer `d3566f04...`), matching file/code and disclosed in `README.md` and `ADR-0001`. |
| **`A06`** | `minor` | **CLOSED** | `README.md` and `ADR-0001` label `group_int2` as zero-less symmetric 4-level absmax (`{-a, -a/3, +a/3, +a}`, `G=32`), document its Layer 0–1 Key norm inflation (`||K_hat||/||K|| = 1.79`), and anchor primary comparisons on `kivi_2bit` and `group_nf2`. |
| **`A07`** | `minor` | **CLOSED** | `ADR-0001` updated with exact out-of-sample 4D MSE (`0.09721` vs exact analytical 1D `0.11748` = `-17.25%`; pure Hurwitz `0.10497` = `-10.6%`), clarifies `W.proj` as classical shape-gain VQ analogy and Hadamard $M_{64}$ in production; `README.md` populated with `0` numerical mismatches; valid `git_commit` recorded. |
| **`A08`** | `minor` | **CLOSED** | Verified fail-fast `ValueError` in `__init__` on 8/8 invalid `group_size` combinations for both `PhysicalQuantizedKVCache` and `PhysicalQuantizedCacheLayer`. Strict `pytest -W error::FutureWarning -W error::UserWarning` passes 100% with 0 warnings including `tests/test_benchmarks_unit.py`. |
| **`A09`** | `minor` | **CLOSED** | Updated `README.md` Suite 3 short-prompt disclosure to report the exact measured `effective_total_bpw` ranges (`3.865–4.191 bpw` on full 192-token runs, `2.500–5.590 bpw` on natural-EOS runs, up to `6.759 bpw` on early-EOS collapsing baselines). |

---

## Evidence Matrix Across All 5 Attack Vectors

| Attack Vector | Final Status | Independent Verification Summary |
|---|---|---|
| **1. Physical Byte Integrity & Hidden Storage** | **PASS** | Exact `2.500 bpw` (`6.40x` vs FP16), `20 * N / 64` bytes, bit-exact `to_raw_bytes() -> from_raw_bytes()`, zero `untyped_storage()` aliasing on `H=1` and `H=2`, 8/8 injection attacks blocked by `inspect_live_tensors()`, O(1) read-only constant tables (`20.5 KiB` fundamental) transparently disclosed. |
| **2. Precision Leakage & Zero-Calibration Provenance** | **PASS** | Zero FP32/FP64 leakage between `pack_tensor` and `unpack_tensor`. Independent in-memory regeneration of `generate_hurwitz_4d_vq_codebook()` matches `codebook_hurwitz4d.npy` bit-for-bit (`max_diff = 0.0`, purely synthetic $\mathcal{N}(0, I_4)$, zero LLM/WikiText data). |
| **3. Experimental Fairness, Causality & Baseline Rigor** | **PASS** | Zero causal leakage in WikiText-2 Track A/B (verified via counterfactual future-perturbation tests) and Two-Stage Retrieval (0 false positives across all runs). `kivi_2bit` verified faithful to ICML 2024; `group_nf2` verified optimal via `scipy.integrate.quad`; `group_int2` verified bug-free (zero-less pathology documented). |
| **4. Canonical JSON Recalculation & Parity** | **PASS (0 DISCREPANCIES)** | Full independent recalculation over `results/benchmark_results_audited.json` confirmed 0 arithmetic errors across `c0..15`, `c1..15`, Retrieval, and Generation, 0 `NaN`/`Inf`, exact checkpoint equality, and 100% `live_tensor_audit` pass rate. |
| **5. Formal Test Suite & Mathematical Attribution** | **PASS** | Zero test tautologies; Hypothesis fuzzing + negative controls pass with 0 warnings; honest Level-1 unconditional provenance (zero $H_0$ dependence, no Geometric Langlands claim, explicit disclosure that reversible LUT $\Gamma \in S_{256}$ preserves entropy without reducing MSE). |

---

## Diagnostic Note: `group_int2` Collapse & `kivi_2bit` Exactness

1. **`group_int2` has zero implementation bugs:** It faithfully implements symmetric 4-level zero-less absmax uniform quantization $\{-a, -a/3, +a/3, +a\}$ (`G=32`, 1 FP16 scale = `2.500 bpw`). On `Qwen2.5-0.5B` Layers 0–1 ($\max|K| = 130.5\text{–}150.5$), having no zero level maps near-zero coordinates to $\pm a/3 \approx \pm 50$, inflating $\|\hat{K}\|/\|K\| = 1.790$ (`K_relMSE = 1.897`). A control experiment on `0.5B` Window 0 Track B (`FP16 = 9.252`) confirmed **all** per-token INT2/NF2 variants collapse (`group_int2`: `16,952.95`; `int2_sym_clipped 0.7`: `2,329.08`; `int2_asym_pertoken G=64`: `1,127.20`; `group_nf2`: `211.38`; `int2_ternary {-a,0,+a}`: `125.96`), whereas dual-axis methods remain stable (`kivi_2bit`: `15.92`; `chargedbits_v2_dualaxis`: `12.28`; `chargedbits_v2_pure_hurwitz`: `11.44`).
2. **`kivi_2bit` matches ICML 2024:** Verified exhaustive 2-bit bit-packing (`256/256`), axis transposition (`K per_channel`, `V per_token`), constant/degenerate edge cases (`0` NaNs), and strong real-model accuracy (`15/15` on 1.5B Retrieval, `10.99` PPL on 3B).
