---
title: Hurwitz-4D 2.5-bpw KV-Cache Compression
emoji: 🔷
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Live 6.40x physical KV-cache compression via 4D Hurwitz
models:
  - Qwen/Qwen2.5-0.5B-Instruct
  - Qwen/Qwen2.5-1.5B-Instruct
  - Qwen/Qwen2.5-3B-Instruct
  - HuggingFaceTB/SmolLM2-1.7B-Instruct
---

# Hurwitz-4D Physical KV-Cache Compression (`ChargedBits-v2`)

Live ZeroGPU interactive benchmark and reference explorer for unconditional, zero-shot, byte-exact **`2.500 bits/element` (`6.40×` vs. FP16)** physical KV-cache compression (`torch.uint8` packed codes + `torch.float16` metadata) using 4D Hurwitz integer quaternion lattices ($D_4$) and incoherent Walsh-Hadamard mixing.

Run live inference on **`Qwen2.5-0.5B / 1.5B / 3B-Instruct`** and **`SmolLM2-1.7B-Instruct`** (Llama family, 32 MHA KV heads, `attention_bias=False`) against **`KIVI-2bit`** (ICML 2024) and a controlled **`Hadamard + 1D NF2`** ablation at identical physical RAM budgets.

- **Technical Preprint (13-page PDF):** [diegosaid.com/papers/hurwitz-4d-kv-cache-2026.pdf](https://diegosaid.com/papers/hurwitz-4d-kv-cache-2026.pdf)
- **GitHub Repository (MIT, 167 pytest+Hypothesis tests):** [redcpp/hurwitz-kv-chargedbits](https://github.com/redcpp/hurwitz-kv-chargedbits)
- **Independent Red-Team Audit (`APPROVED`):** [audit/RED_TEAM_AUDIT.md](https://github.com/redcpp/hurwitz-kv-chargedbits/blob/main/audit/RED_TEAM_AUDIT.md)
- **Author:** Diego Said Anaya-Mancilla ([diegosaid.com](https://diegosaid.com))
