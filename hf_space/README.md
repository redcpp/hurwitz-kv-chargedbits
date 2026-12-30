---
title: Hurwitz-4D 2.5-bpw KV-Cache Compression
emoji: 🔷
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: mit
short_description: Live 6.40x physical KV-cache compression (2.500 bpw) vs KIVI & Hadamard-1D
---

# Hurwitz-4D Physical KV-Cache Compression (`ChargedBits-v2`)

Interactive demo of unconditional, zero-shot, byte-exact **`2.500 bits/element` (`6.40×` vs. FP16)** physical KV-cache compression using 4D Hurwitz integer quaternion lattices ($D_4$) on `Qwen/Qwen2.5-0.5B-Instruct`, alongside the full audited 4-model scaling results (`Qwen2.5-0.5B / 1.5B / 3B` + `SmolLM2-1.7B` Llama).

- **GitHub Repository (MIT, 167 pytest+Hypothesis tests):** [redcpp/hurwitz-kv-chargedbits](https://github.com/redcpp/hurwitz-kv-chargedbits)
- **Independent Red-Team Audit (`APPROVED`):** [audit/RED_TEAM_AUDIT.md](https://github.com/redcpp/hurwitz-kv-chargedbits/blob/main/audit/RED_TEAM_AUDIT.md)
- **Author:** Diego Said Anaya ([diegosaid.com](https://diegosaid.com))
