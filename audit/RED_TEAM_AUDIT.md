# Auditoría Adversarial Red-Team — `qwen_kv_chargedbits` (ChargedBits-v2 Hurwitz-4D)

- **Objeto auditado:** `/Users/diego/Documents/investigaciones/gln-cs-experiments/experiments/qwen_kv_chargedbits/`
- **Rol del auditor:** Red-Team independiente (`Builders != Breakers`, estándar Big-Four / revisor ICML)
- **Fechas:** Ronda 1 (`2026-12-29`) · Ronda 2 Verificación de Remediación (`2026-12-30`, commit `76680bb5f1966f6ebf795deb0563cd0de4c24e65`)
- **Entorno de verificación:** macOS arm64 (Apple M4, 24 GB RAM, MPS), Python 3.12.15, PyTorch 2.16.0, Transformers 5.27.1, `pytest` 9.2.0
- **Alcance de escritura:** Solo lectura sobre `src/`, `tests/`, `scripts/`, `docs/`, `README.md`, `results/` y repositorio de referencia; reporte emitido en `audit/RED_TEAM_AUDIT.md` y `audit/hallazgos.json`.

---

## Veredicto Global (Post-Ronda 2)

> ### **VEREDICTO FINAL: `APROBADO`**
>
> **0 hallazgos bloqueantes abiertos · 0 hallazgos importantes abiertos.**
>
> Todos los **8 hallazgos de Ronda 1 (`A01`–`A08`) fueron remediados y verificados de manera independiente** mediante re-ejecución directa de los ataques adversariales, `pytest` estricto con warnings como errores (`153/153 passed`, 0 warnings), recálculo completo desde cero sobre el nuevo `results/benchmark_results_audited.json` (commit `76680bb5f1966f6ebf795deb0563cd0de4c24e65`, paridad exacta con los 3 checkpoints) y cotejo dígito por dígito de `README.md` y `ADR-0001`.
>
> Solo queda registrada **1 observación menor cosmética (`A09`, no bloqueante)** sobre la redacción del intervalo aproximado `~2.54–4.92 bpw` en `README.md:94` frente al rango medido exacto en Suite 3 (`3.865–4.191 bpw` en corridas completas de 192 tokens; `2.500–5.590 bpw` incluyendo terminaciones EOS naturales en métodos sanos; hasta `6.759 bpw` en líneas base colapsadas).

### Conteo de Hallazgos (Ronda 1 vs. Ronda 2)

| Severidad | Ronda 1 (Detectados) | Cerrados en Ronda 2 | Abiertos Post-Ronda 2 | IDs Abiertos |
|---|---:|---:|---:|---|
| **`bloqueante`** | 0 | 0 | **0** | — |
| **`importante`** | 4 (`A01`–`A04`) | 4 (`A01`–`A04`) | **0** | — |
| **`menor`** | 4 (`A05`–`A08`) | 4 (`A05`–`A08`) | **1** *(nuevo cosmético)* | `A09` |
| **Total** | **8** | **8** | **1** | `A09` |

---

## Verificación de Remediación — Ronda 2 (Commit `76680bb`)

| ID | Severidad | Estado R2 | Verificación Independiente Ejecutada en Ronda 2 |
|---|---|---|---|
| **`A01`** | `importante` | **CERRADO** | Verificado `max_new_tokens=192`, bloque `methodology_disclosure` (`token_0_from_fp16_prefill=true`, `compressed_block_bpw=2.5`) en los 3 modelos, divulgación explícita en `README.md` (incluyendo confirmación directa de que Prompt 2 supera 192 tokens incluso en FP16 en los 3 modelos). Todos los métricas de Suite 3 recalculan con `0` errores y `storage_exact_match=True` en 54/54 corridas. *(Ver micro-nota cosmética `A09`.)* |
| **`A02`** | `importante` | **CERRADO** | `chargedbits_v2_pure_hurwitz` está presente, auditado y recalculado con `0` errores en las **3 suites y 3 modelos**. En Retrieval obtiene **`39/45 (86.7%)`** —incluyendo **`15/15 (100.0%)` en Qwen2.5-3B** (superando incluso a `dualaxis` `14/15` en 3B, y con `0` falsos positivos: 39/39 respuestas son códigos limpios de 6 dígitos)— y en Generation supera a `kivi_2bit` en los 3 modelos (`0.4735 / 0.5904 / 0.6411`). Tanto `README.md` como `ADR-0001` reportan abiertamente su ventaja en PPL Track B en `0.5B` (`-22.4%`) y `1.5B` (`-8.8%`). |
| **`A03`** | `importante` | **CERRADO** | Re-ejecutado ataque `B=1, H=1` (`L=65 -> res=1`): `K=128/128 B`, `V=128/128 B`, `storage_exact_match=True`, `passed=True` (corregido vía `.clone()` en `kv_cache.py:196-197`). Re-ejecutados **8 ataques de inyección** contra `inspect_live_tensors()` (`np.ndarray`, `bytes(65536)`, `bytearray(1024)`, `memoryview`, `array.array('f')`, vista aliada `H=1` en `k_residual`, `np.ndarray` anidado en `dict`, `bytes(1)`): **8/8 capturados con `AssertionError`**. 100% de `live_tensor_audit` en JSON cumple `storage_exact_match == True` y `total_walked_bytes == total_untyped_storage_bytes == total_stored_bytes`. |
| **`A04`** | `importante` | **CERRADO** | Recalculado `compressed_chunks_only` (`chunks 1..15`, `3,836` tokens predichos por modelo) desde `window_compressed_chunks_ppl` y `window_compressed_chunks_kl` en todos los modelos, tracks y métodos: **0 discrepancias**. `README.md` tabula `c0..15` y `c1..15` lado a lado y divulga explícitamente el colapso de Track A (`R=0`) en todos los métodos. |
| **`A05`** | `menor` | **CERRADO** | `environment.static_o1_constants_bytes` (`20,992 B` fundamentales / `52,816 B` totales) coincide byte a byte con `_DeviceAssets` vivo; `environment.codebook_sha256` registra ambos digests exactos (`374781e3...` `.npy` y `d3566f04...` buffer `float64`), coincidentes con archivo/código y divulgados en `README.md` y `ADR-0001`. |
| **`A06`** | `menor` | **CERRADO** | `README.md` y `ADR-0001` etiquetan `group_int2` como simétrico 4-niveles sin cero (`{-a, -a/3, +a/3, +a}`, `G=32`), explican la inflación de norma `||K_hat||/||K|| = 1.79` en Capas 0–1 y anclan la evaluación en `kivi_2bit` y `group_nf2`. |
| **`A07`** | `menor` | **CERRADO** | `ADR-0001` actualizado con MSE fuera de muestra (`0.09721` vs analítica `0.11748` = `-17.25%`; `pure_hurwitz` `0.10497` = `-10.6%`), precisa analogía `W.proj` vs shape-gain VQ y mezcla Hadamard $M_{64}$ en producción; `README.md` poblado (108 líneas, **0 errores numéricos** contra el JSON); `git_commit = 76680bb5f1966f6ebf795deb0563cd0de4c24e65` verificado y 3/3 checkpoints idénticos (`==`). |
| **`A08`** | `menor` | **CERRADO** | Verificado fallo rápido (`ValueError` en `__init__`) en 8/8 combinaciones inválidas de `group_size` tanto en `PhysicalQuantizedKVCache` como en `PhysicalQuantizedCacheLayer`. `uv run pytest -v -W error::FutureWarning -W error::UserWarning` pasa **153/153 en 6.62s con 0 warnings**, incluyendo `tests/test_benchmarks_unit.py`. |
| **`A09`** | `menor` | **ABIERTO (cosmético)** | Micro-observación no bloqueante: `README.md:94` escribe `~2.54–4.92 bpw` (y `methodology_disclosure` `~3.0-4.9 bpw`); los valores exactos medidos en las 54 corridas comprimidas de Suite 3 son `3.865–4.191 bpw` en corridas completas de 192 tokens (`n=29`), `2.500–5.590 bpw` incluyendo terminaciones EOS naturales en métodos sanos (`chargedbits_v2_dualaxis` termina Prompt 1 en 80–82 tokens con `5.506–5.590 bpw`; `kivi_2bit` en 89 tokens con `2.500 bpw`), y hasta `6.759 bpw` en colapsos tempranos (`group_nf2` 20 tokens). |

---

## Matriz de Evidencia por Vector de Ataque (Estado Final Post-Ronda 2)

| Vector | Estado Final | Resumen de Evidencia Independiente |
|---|---|---|
| **1. Integridad física de bytes y almacenamiento oculto** | **PASA** | Exacto `2.500 bpw` (`6.40x` vs FP16), `20 * N / 64` bytes, `to_raw_bytes() -> from_raw_bytes()` bit-exacto, `H=1` y `H=2` sin fuga de `untyped_storage()`, 8/8 ataques a `inspect_live_tensors()` bloqueados, constantes $O(1)$ (`20.5 KiB` / `51.6 KiB`) divulgadas y verificadas. |
| **2. Fuga de precisión y cero calibración** | **PASA** | Cero FP32/FP64 entre `pack_tensor` y `unpack_tensor`. Regeneración en memoria de `generate_hurwitz_4d_vq_codebook()` coincide bit a bit (`max_diff = 0.0`) con `codebook_hurwitz4d.npy`; ambos SHA-256 (`.npy` `374781e3...` y raw `f64` `d3566f04...`) verificados y divulgados. |
| **3. Equidad experimental, causalidad y líneas base** | **PASA** | Cero fuga causal en WikiText-2 Track A/B y Retrieval Etapa 1→2 (0 falsos positivos en todos los métodos). `kivi_2bit` fiel a ICML'24 (`15/15` en Retrieval 1.5B, PPL `10.99` en 3B); `group_nf2` con centroides Lloyd-Max verificados por `scipy.integrate.quad`; `group_int2` sin bug (patología zero-less documentada); `chargedbits_v2_pure_hurwitz` evaluado en las 3 suites; `compressed_chunks_only` (`c1..15`) y divulgación de Suite 3 incorporados. |
| **4. Recálculo canónico del JSON e integridad** | **PASA (0 DISCREPANCIAS)** | Recálculo completo sobre el nuevo `results/benchmark_results_audited.json` (commit `76680bb...`): **0 errores aritméticos** en `c0..15`, `c1..15`, Retrieval y Generation (`max_new_tokens=192`); `0` `NaN`/`Inf`; 3/3 checkpoints idénticos (`==`); 100% `live_tensor_audit` con `passed=True` y `storage_exact_match=True`. |
| **5. Rigor de pruebas y atribución matemática** | **PASA** | `153/153` pruebas en `6.62s` bajo `-W error::FutureWarning -W error::UserWarning` (0 warnings, 0 tautologías); `README.md` y `ADR-0001` exactos dígito por dígito y honestos sobre origen Nivel-1 incondicional (sin $H_0$, sin Geometric Langlands, `LUT` no reduce MSE, `W.proj` como inspiración de shape-gain VQ, Hadamard $M_{64}$ en producción). |

---

## Investigación Profunda (Ronda 1 — Preservada como Evidencia): Colapso de `group_int2` y Exactitud de `kivi_2bit`

1. **`group_int2` sin bugs de implementación:** Implementa fielmente cuantización uniforme simétrica absmax de 4 niveles sin nivel cero $\{-a, -a/3, +a/3, +a\}$ (`G=32`, 1 escala FP16 = `2.500 bpw`). En Capas 0–1 de `Qwen2.5-0.5B` ($\max|K| = 130.5–150.5$), la ausencia de nivel cero empuja coordenadas cercanas a cero hacia $\pm a/3 \approx \pm 50$, inflando $\|\hat{K}\|/\|K\| = 1.790$ (`K_relMSE = 1.897`). El experimento de control en `0.5B` Window 0 Track B (`FP16 = 9.252`) confirmó que **todas** las variantes per-token INT2/NF2 colapsan (`group_int2`: `16,952.95`; `int2_sym_clipped 0.7`: `2,329.08`; `int2_asym_pertoken G=64`: `1,127.20`; `group_nf2`: `211.38`; `int2_ternary {-a,0,+a}`: `125.96`), frente a las variantes dual-axis (`kivi_2bit`: `15.92`; `chargedbits_v2_dualaxis`: `12.28`; `chargedbits_v2_pure_hurwitz`: `11.44`).
2. **`kivi_2bit` fiel a ICML 2024:** Verificados empaquetamiento 2-bit exhaustivo (`256/256`), transposición de ejes (`K per_channel`, `V per_token`), casos borde (`range ∈ {0, 1e-6, 1e-4, 1e-3, 65000}` sin `NaN`) y desempeño empírico fuerte (`15/15` en Retrieval 1.5B, `10.99` PPL en 3B).

---

## Tabla Canónica Final Recalculada (Ronda 2, `76680bb`, 0 Discrepancias)

| Modelo | Track B FP16 (`c0..15` / `c1..15`) | `kivi_2bit` (`c0..15` / `c1..15`) | `pure_hurwitz` (`c0..15` / `c1..15`) | `dualaxis` (`c0..15` / `c1..15`) | Retrieval (`kivi` / `pure` / `dual`) | Gen 192-tok ROUGE-L (`kivi` / `pure` / `dual`) |
|---|---|---|---|---|---|---|
| **Qwen2.5-0.5B** | `15.7441` / `14.8875` | `24.0111` / `23.3534` | **`18.0192` / `17.1931`** | `18.6755` / `17.8619` | `1/15` / `9/15` / **`12/15`** | `0.2802` / `0.4735` / **`0.6385`** |
| **Qwen2.5-1.5B** | `10.7157` / `10.1859` | `12.9128` / `12.4281` | **`11.5388` / `11.0226`** | `11.6183` / `11.1037` | `15/15` / `15/15` / `15/15` | `0.4902` / `0.5904` / **`0.6679`** |
| **Qwen2.5-3B** | `9.3976` / `8.8849` | `10.9874` / `10.4968` | `10.1201` / `9.6153` | **`9.9876` / `9.4811`** | `11/15` / **`15/15`** / `14/15` | `0.6058` / `0.6411` / **`0.6908`** |
| **Retrieval Total** | — | — | — | — | `27/45` (`60.0%`) / `39/45` (`86.7%`) / **`41/45` (`91.1%`)** | — |
