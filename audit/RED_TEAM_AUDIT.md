# Auditoría Adversarial Red-Team — `qwen_kv_chargedbits` (ChargedBits-v2 Hurwitz-4D)

- **Objeto auditado:** `/Users/diego/Documents/investigaciones/gln-cs-experiments/experiments/qwen_kv_chargedbits/`
- **Rol del auditor:** Red-Team independiente (`Builders != Breakers`, estándar Big-Four / revisor ICML)
- **Fecha:** 2026-12-29
- **Entorno de verificación:** macOS arm64 (Apple M4, 24 GB RAM, MPS), Python 3.12.15, PyTorch 2.16.0, Transformers 5.27.1, `pytest` 9.2.0
- **Alcance de escritura:** Solo lectura sobre `src/`, `tests/`, `scripts/`, `docs/`, `results/` y repositorio de referencia; reporte emitido en `audit/RED_TEAM_AUDIT.md` y `audit/hallazgos.json`.

---

## Veredicto Global

> ### **VEREDICTO: `APROBADO CON PENDIENTES MENORES`**
>
> **No se detectaron hallazgos bloqueantes.** Los resultados principales en `results/benchmark_results_audited.json` son **físicamente íntegros, causalmente herméticos, aritméticamente exactos y libres de calibración sobre datos LLM**. Todos los métodos comprimidos cumplen `2.500 bpw` exactos (`6.40x` vs FP16) con ida y vuelta bit a bit desde bytes crudos, la línea base `kivi_2bit` (ICML 2024) es fiel y competitiva, y la suite de `140/140` pruebas es genuina y no tautológica.
>
> Sin embargo, existen **4 hallazgos importantes** que **deben divulgarse explícitamente en toda publicación o remediarse antes de reutilizar la caché en producción** (en particular: el presupuesto efectivo `4.63–4.89 bpw` y token 0 en FP16 de Suite 3; la victoria de `chargedbits_v2_pure_hurwitz` sobre `dualaxis` en 0.5B y 1.5B pese a su exclusión de Suites 2 y 3; el aliasing de `untyped_storage()` en `B=1, H=1` más los puntos ciegos de `inspect_live_tensors()`; y la dilución por Chunk 0 FP16 en Track B junto al colapso de Track A `R=0`).

### Conteo por Severidad

| Severidad | Cantidad | IDs |
|---|---:|---|
| **`bloqueante`** | **0** | — |
| **`importante`** | **4** | `A01`, `A02`, `A03`, `A04` |
| **`menor`** | **4** | `A05`, `A06`, `A07`, `A08` |
| **Total** | **8** | `A01`–`A08` |

---

## Matriz de Evidencia por Vector de Ataque

| Vector | Estado | Hallazgos | Resumen de Verificación Independiente |
|---|---|---|---|
| **1. Integridad física de bytes y almacenamiento oculto** | **PASA EN RUNS QWEN2.5** *(defectos en `H=1` y auditor)* | `A03` (`importante`), `A05` (`menor`) | En los 3 modelos Qwen2.5 (`H=2`), la caché limpia tiene **0 bytes ocultos**: `untyped_storage().nbytes() == payload_bytes == 20 * N / 64` en los 7 métodos comprimidos; `to_raw_bytes() -> from_raw_bytes()` es idéntico bit a bit (`torch.equal`); `H=2` no sufre aliasing al recortar residual (`256 == 256 B`). **Defectos hallados:** en `B=1, H=1` (MQA), `.contiguous()` es no-op y filtra `8,320 B` de `untyped_storage()` para `128 B` lógicos (`65x`); además, `inspect_live_tensors()` puede evadirse con `np.ndarray` o `bytes`. Constantes globales $O(1)$ verificadas: `20.5 KiB` fundamentales para `chargedbits_v2_dualaxis` (`51.58 KiB` total `_DeviceAssets`), aún no divulgadas en JSON/docs. |
| **2. Fuga de precisión y cero calibración** | **PASA** | `A05` (`menor`) | **Cero fugas FP32/FP64:** `mu`, `xi`, `min`, `scale`, `amax`, `rms`, `core_rms` se redondean a `torch.float16` dentro de `pack_tensor` antes de serializar y `unpack_tensor` solo lee `codes_u8` + `meta_fp16`. Al regenerar `generate_hurwitz_4d_vq_codebook()` en memoria desde $\mathcal{N}(0, I_4)$ sintético puro se obtuvo **`max_diff = 0.0`** y SHA-256 idéntico (`374781e338393423f6ff5f398449dda7538680ad0f1b1c453b9eddd0032bb1c2`) al archivo `codebook_hurwitz4d.npy`. Nota menor: el JSON registra el SHA-256 del buffer `float64` crudo (`d3566f04...`, también válido) en vez del archivo `.npy`. |
| **3. Equidad experimental, causalidad y líneas base** | **PASA CAUSALIDAD Y BASELINES** *(caveats importantes en Suites 1–3)* | `A01`, `A02`, `A04` (`importantes`), `A06` (`menor`) | **Cero fuga causal** en WikiText-2 Track A/B y en Retrieval Etapa 1→2 (0 falsos positivos en 149 aciertos; 144/149 son el código limpio de 6 dígitos). **`kivi_2bit`** es implementación fiel ICML 2024 (15/15 en Retrieval 1.5B, PPL 10.99 en 3B). **`group_nf2`** usa centroides Lloyd-Max exactos (`0.11748185` vía cuadratura). **`group_int2`** no tiene bug (diagnóstico profundo abajo). **Caveats importantes:** Suite 3 genera token 0 en FP16 y opera a `4.63–4.89 bpw`; `chargedbits_v2_pure_hurwitz` gana a `dualaxis` en 0.5B/1.5B pero se omitió de Suites 2–3; Track B incluye Chunk 0 100% FP16 (`6.26%`) y Track A `R=0` colapsa en todos los métodos. |
| **4. Recálculo canónico del JSON e integridad** | **PASA (0 DISCREPANCIAS)** | — | Recálculo independiente desde `window_audits`, `trials` y `prompts` en los 3 modelos: **0 discrepancias** en `ppl`, `delta_ppl_vs_fp16`, `rel_ppl_increase_pct`, `mean_nll`, `mean_kl_vs_fp16`, `overall_accuracy`, `accuracy_by_context_len`, `accuracy_by_depth`, `first_divergence_token_idx`, `prefix_exact_match_tokens`, `token_exact_match_pct`, `rouge_l_f1_vs_fp16` y medias agregadas. `0` valores `NaN`/`Inf`. Los 3 checkpoints coinciden exactamente (`==`) con el JSON consolidado. Cada ventana WikiText-2 y cada prefill Etapa 1 de Retrieval cumple `passed=True`, `residual=0`, `bpw=2.500`. |
| **5. Rigor de pruebas y atribución matemática** | **PASA CON MATICES MENORES** | `A07`, `A08` (`menores`) | `uv run pytest -v`: **140/140 pasan en 5.40s**, sin tautologías (Hypothesis, controles negativos de tamper SHA-256, tensores ocultos y fuga causal per-channel, cuadratura `scipy`, HF `generate()` en CPU+MPS). ADR-0001 es honesto sobre el origen Nivel-1 incondicional (sin $H_0$) y sobre que la LUT reversible $\gamma \in S_{16}$ no reduce MSE. Matices menores: MSE fuera de muestra `0.09721` (`-17.25%` vs analítica `0.11748`) frente a `0.09604` (`-18.6%` in-sample), `W.proj` como analogía de shape-gain VQ, `build_hurwitz_orthogonal_64` no usado en producción, `README.md` vacío y `git_commit: null`. |

---

## Investigación Profunda: Colapso de `group_int2` y Exactitud de `kivi_2bit`

### 1. ¿Por qué `group_int2` colapsó a PPL `18,373–102,977`? (Sin bug — patología matemática verificada)

La inspección línea por línea de `_pack_group_int2` y `_unpack_group_int2` (`src/qwen_kv_chargedbits/quantizers.py:421-435`) y la prueba exhaustiva de los 256 patrones de `_pack_2bit`/`_unpack_2bit` confirman **cero bugs de implementación**: los 4 niveles reconstruidos son exactamente $\{-a, -a/3, +a/3, +a\}$ con $a = \mathrm{fp16}(\max|x|)$ en bloques de $G=32$ (`8 B uint8 + 2 B fp16 = 10 B / 32 = 2.500 bpw`).

Al medir sobre tensores KV reales post-RoPE de `Qwen/Qwen2.5-0.5B-Instruct` (WikiText-2 test, 256 tokens), aparece la causa exacta:

- **Capa 0:** $\max|K| = 130.50$, mediana$(\max|x|/\mathrm{rms}) = 3.48$ → `group_int2` produce `K_relMSE = 0.91434` con inflación de norma $\|\hat{K}\|/\|K\| = \mathbf{1.466}$ y `V_relMSE = 0.57271` ($\|\hat{V}\|/\|V\| = 1.358$).
- **Capa 1:** $\max|K| = 150.50$, mediana$(\max|x|/\mathrm{rms}) = 3.99$ → `group_int2` produce **`K_relMSE = 1.89749`** (peor que devolver ceros, cuya rel-MSE es `1.000`!) con inflación de norma $\|\hat{K}\|/\|K\| = \mathbf{1.790}$ y **`V_relMSE = 1.00022`** ($\|\hat{V}\|/\|V\| = 1.555$).
- **Mecanismo matemático:** Como la cuantización uniforme simétrica de 4 niveles **carece de nivel cero**, un único canal con sesgo DC de `~150` en un bloque de 32 elementos empuja a las otras 31 coordenadas cercanas a cero hacia $\pm a/3 \approx \pm 50$, disparando las normas y los productos punto de atención.
- **Experimento de control en `Qwen2.5-0.5B` (Window 0, Track B `post_return_flush`, `FP16 = 9.252`):**

| Variante por token / dual-axis (2.500 bpw) | PPL Window 0 Track B | Diagnóstico |
|---|---:|---|
| `group_int2` (repo: sim. 4 niveles sin cero `±a, ±a/3`, `G=32`) | `16,952.95` | Fiel a sim. absmax 4-level; explosión por ausencia de cero |
| `int2_sym_clipped` (`0.7 * amax`, 4 niveles, `G=32`) | `2,329.08` | Sigue colapsando severamente |
| `int2_asym_pertoken` (min-max asim. per-token, `G=64`) | `1,127.20` | Incluso asimétrico per-token colapsa por sesgos de canal |
| `group_nf2` (repo: Lloyd-Max RMS, `G=32`) | `211.38` | Escala RMS evita explosión de norma (`\|\|Khat\|\|/\|\|K\|\| = 0.634`), pero colapsa en 0.5B/1.5B |
| `int2_ternary` (sim. 3 niveles con cero `{-a, 0, +a}`, `G=32`) | `125.96` | Nivel cero mitiga inflación, pero sigue 13.6x peor que FP16 |
| **`kivi_2bit` (repo: ICML'24 K per-channel, V per-token, `G=64`)** | **`15.92`** | **Línea base SOTA fiel; colapsa K_relMSE en Capa 0–1 a `0.00085–0.00199`** |
| **`chargedbits_v2_dualaxis` (repo: Hurwitz-4D VQ, `G=64`)** | **`12.28`** | **Reduce V_relMSE 3x–6x frente a KIVI (`0.087–0.091` vs `0.23–0.53`)** |
| **`chargedbits_v2_pure_hurwitz` (repo: Hurwitz algebraico puro, `G=64`)** | **`11.44`** | **Mejor PPL en 0.5B y 1.5B sin ningún refinamiento VQ** |

### 2. Verificación de exactitud de `kivi_2bit` (ICML 2024)

- **Ejes y empaquetamiento verificados:** Keys `per_channel` (`transpose(-2,-1)` → bloques de 64 tokens por canal) y Values `per_token` (bloques de 64 canales por token), con `min` y `scale = (max - min)/3` en `float16` (`16 B uint8 + 4 B fp16 = 20 B / 64 = 2.500 bpw`).
- **Casos borde verificados:** `range ∈ {0, 1e-6, 1e-4, 1e-3, 65000}` arrojaron `has_nan = False` y errores exactos (`0.0` en rango nulo/subnormal).
- **Prueba empírica de no-strawman:** `kivi_2bit` alcanza **15/15 (100.0%)** en Retrieval sobre `Qwen2.5-1.5B-Instruct`, **11/15 (73.3%, 5/5 a L=4096)** en `Qwen2.5-3B-Instruct` y **PPL `10.99`** (`+1.59` vs FP16 `9.40`, `82.4%` acuerdo top-1) en 3B Track B.

---

## Detalle de Hallazgos y Criterios de Remediación

### Hallazgos Importantes (`importante`)

1. **`A01` — Suite 3 (`eval_side_by_side_generation`): Token 0 siempre en FP16, cola de prompt en FP16 (`4.63–4.89 bpw`) y truncamiento del Prompt 2** (`src/qwen_kv_chargedbits/benchmarks.py:1044-1126`)
   - **Problema:** Al usar `post_return_flush` en prompts cortos no múltiplos de 64 (`168`, `165`, `248`), el prefill entero corre en FP16 (por lo que `0/45` corridas comprimidas divergen en el token 0, incluso `group_int2`), los últimos `37–56` tokens (las preguntas/instrucciones) quedan en residual FP16, el `effective_total_bpw` real es `4.632–4.887 bpw` (con variaciones por EOS temprano entre `2.708` y `6.759 bpw`), y `max_new_tokens=64` corta el problema aritmético antes del primer cálculo incluso en FP16.
   - **Criterio de aceptación:** Divulgar explícitamente el `effective_total_bpw` real (`~4.6–4.9 bpw`) y el prefill FP16 del token 0 en cualquier reporte; no presentar Suite 3 como `2.500 bpw / 6.40x`.

2. **`A02` — `chargedbits_v2_pure_hurwitz` supera a `chargedbits_v2_dualaxis` en 0.5B y 1.5B Track B, pero se omite de Suites 2 y 3** (`src/qwen_kv_chargedbits/benchmarks.py:72-91`)
   - **Problema:** En Track B, `pure_hurwitz` vence a `dualaxis` en `0.5B` (`18.0192` vs `18.6755`, `-22.4%` menos ΔPPL) y `1.5B` (`11.5388` vs `11.6183`); `dualaxis` solo gana en `3B` (`9.9876` vs `10.1201`). Excluir `pure_hurwitz` de Retrieval y Generation deja incompleta la ablación principal del método.
   - **Criterio de aceptación:** Reportar honestamente la victoria de `pure_hurwitz` en 0.5B y 1.5B e incluirlo en Suites 2 y 3 en la siguiente ejecución.

3. **`A03` — Fuga de `untyped_storage()` en `B=1, H=1` (`.contiguous()` no-op) y puntos ciegos de `inspect_live_tensors()`** (`src/qwen_kv_chargedbits/kv_cache.py:194-195, 663-800`)
   - **Problema:** En modelos con `H=1` (MQA), `k_residual[:, :, n_flush:, :].contiguous()` no copia y retiene el buffer completo (`8,320 B` para `128 B` lógicos). Además, `inspect_live_tensors()` no revisa `untyped_storage().nbytes()` ni detecta `numpy.ndarray`/`bytes` inyectados. *(Confirmado: NO afecta los resultados de Qwen2.5-0.5B/1.5B/3B porque todos usan `H=2` y la caché limpia no contiene objetos ocultos.)*
   - **Criterio de aceptación:** Cambiar `.contiguous()` por `.clone()` en `kv_cache.py:194-195` y endurecer `inspect_live_tensors()` contra `np.ndarray`/`bytes` y vistas con `untyped_storage().nbytes() > numel()*element_size()`.

4. **`A04` — Dilución por Chunk 0 (100% FP16) en Track B y colapso de Track A (`R=0`)** (`src/qwen_kv_chargedbits/benchmarks.py:345-417`)
   - **Problema:** En Track B, Chunk 0 (`6.26%` de los tokens predichos) se evalúa en 100% FP16 para todos los métodos (`25.9085` en 0.5B Window 0), diluyendo ligeramente el `rel_ppl_increase_pct` (aunque de forma simétrica y sin cambiar rankings). Además, Track A (`R=0` per-token inmediato) colapsa catastróficamente en todos los métodos (`chargedbits_v2_pertoken`: `640.09` en 0.5B, `11,278.29` en 1.5B —peor que `v0` `2,862.97`—, `2,464.26` en 3B).
   - **Criterio de aceptación:** Reportar con claridad que la calidad de `ChargedBits-v2` a `2.500 bpw` requiere tanto Dual-Axis como ventana local deslizante `R=64` (igual que KIVI), y documentar el aporte de Chunk 0 FP16 en Track B.

### Hallazgos Menores (`menor`)

5. **`A05` — Constantes $O(1)$ (`20.5 KiB` / `51.6 KiB`) y doble SHA-256 sin documentar en JSON** (`quantizers.py:258-307`, `primitives.py:34`, `benchmarks.py:151`): divulgar explícitamente `static_o1_constants_bytes` y registrar tanto el SHA-256 del `.npy` (`374781e3...`) como el del buffer crudo `float64` (`d3566f04...`).
6. **`A06` — Nota aclaratoria sobre `group_int2` sin nivel cero** (`quantizers.py:421-435`): precisar en tablas que `group_int2` es simétrico 4-niveles absmax (`±a, ±a/3`) y anclar las conclusiones frente a `kivi_2bit` y `group_nf2`.
7. **`A07` — Precisión en ADR-0001, `README.md` vacío y `git_commit: null`** (`docs/decisions/0001-supersede-chargedbits-v2-hurwitz4d.md`, `primitives.py:31`, `quantizers.py:274`, `README.md`): actualizar MSE teórica fuera de muestra (`0.09721` vs analítica `0.11748` = `-17.25%` en lugar de `-18.6%` in-sample), precisar que `W.proj` es una analogía con shape-gain VQ, explicitar que producción usa `M_64` Hadamard (no `build_hurwitz_orthogonal_64`), llenar `README.md` y fijar un commit Git antes de futuras corridas.
8. **`A08` — Validación temprana de `group_size` y cobertura unitaria de `benchmarks.py`** (`kv_cache.py:87-96, 513-526`, `tests/`): validar `group_size % _METHOD_GROUP_SIZE[method] == 0` en `__init__` y añadir pruebas unitarias para `benchmarks.py` y aliasing `H=1`.

---

## Cierre de Verificación (Tabla Canónica Recalculada)

Todos los valores siguientes fueron recalculados independientemente desde las auditorías crudas de `results/benchmark_results_audited.json` con **0 discrepancias**:

| Modelo | Track B FP16 PPL | Track B `kivi_2bit` PPL (Δ) | Track B `pure_hurwitz` PPL (Δ) | Track B `dualaxis` PPL (Δ) | Retrieval `kivi_2bit` | Retrieval `dualaxis` | Gen ROUGE-L `kivi_2bit` | Gen ROUGE-L `dualaxis` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-0.5B** | `15.7441` | `24.0111` (`+8.27`) | **`18.0192` (`+2.28`)** | `18.6755` (`+2.93`) | `1/15` (`6.7%`) | **`12/15` (`80.0%`)** | `0.2595` | **`0.6638`** |
| **Qwen2.5-1.5B** | `10.7157` | `12.9128` (`+2.20`) | **`11.5388` (`+0.82`)** | `11.6183` (`+0.90`) | **`15/15` (`100.0%`)** | **`15/15` (`100.0%`)** | `0.4877` | **`0.6225`** |
| **Qwen2.5-3B** | `9.3976` | `10.9874` (`+1.59`) | `10.1201` (`+0.72`) | **`9.9876` (`+0.59`)** | `11/15` (`73.3%`) | **`14/15` (`93.3%`)** | `0.6584` | **`0.7209`** |
