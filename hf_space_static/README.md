---
title: Hurwitz-4D 2.5-bpw KV-Cache Compression
emoji: 🔷
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: 6.40x physical KV-cache compression via 4D Hurwitz lattices
---

# Hurwitz-4D Physical KV-Cache Compression (`ChargedBits-v2`)

Interactive benchmark explorer (all 4 models, 60 passkey retrieval trials, 192-token side-by-side generations, and WikiText-2 Hadamard-1D ablation) plus a live in-browser `2.500 bpw` (`6.40×` vs FP16) Hurwitz-4D vs. KIVI vs. Hadamard-1D quantizer lab.

- **Technical Preprint (13-page PDF):** [diegosaid.com/papers/hurwitz-4d-kv-cache-2026.pdf](https://diegosaid.com/papers/hurwitz-4d-kv-cache-2026.pdf)
- **GitHub Repository (MIT, 167 pytest+Hypothesis tests):** [redcpp/hurwitz-kv-chargedbits](https://github.com/redcpp/hurwitz-kv-chargedbits)
- **Red-Team Audit (`APPROVED`):** [audit/RED_TEAM_AUDIT.md](https://github.com/redcpp/hurwitz-kv-chargedbits/blob/main/audit/RED_TEAM_AUDIT.md)
- **Author:** Diego Said Anaya-Mancilla ([diegosaid.com](https://diegosaid.com))
