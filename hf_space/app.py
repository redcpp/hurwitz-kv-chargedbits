"""Live ZeroGPU Hugging Face Space for Hurwitz-4D 2.500 bpw Physical KV-Cache Compression.

Runs real Qwen2.5 (0.5B / 1.5B / 3B) and SmolLM2-1.7B (Llama) inference with genuine
PhysicalQuantizedKVCache (uint8 packed codes + float16 group metadata, audited via
recursive live-tensor inspection) comparing FP16, Group-NF2, KIVI-2bit (ICML'24),
Hadamard+1D NF2, ChargedBits-v2 Pure Hurwitz (0 VQ training), and ChargedBits-v2
Hurwitz-4D VQ at identical 2.500 bpw (6.40x vs FP16).

ZeroGPU rules respected strictly:
- PYTORCH_CUDA_ALLOC_CONF set before importing spaces/torch.
- `import spaces` precedes `import torch`.
- Zero CUDA initialization at module import or global scope.
- `@spaces.GPU` decorates the exact Gradio event handlers.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

try:
    import spaces  # type: ignore[import-not-found]
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(*args, **kwargs):
            def _decorator(fn):
                return fn

            return _decorator

    spaces = _DummySpaces()  # type: ignore[assignment]

import gc
import html
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import gradio as gr
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from qwen_kv_chargedbits.kv_cache import PhysicalQuantizedKVCache

APP_DIR = Path(__file__).resolve().parent
HAYSTACK_PATH = APP_DIR / "haystack_wikitext2_val.txt"
DATA_JSON_PATH = APP_DIR / "data.json"

SUPPORTED_MODELS: list[str] = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
]

MODEL_NOTES: dict[str, str] = {
    "Qwen/Qwen2.5-0.5B-Instruct": "24 layers · GQA 2 KV heads · strong k_proj bias (KIVI 1/15 vs Hurwitz 12/15)",
    "Qwen/Qwen2.5-1.5B-Instruct": "28 layers · GQA 2 KV heads · Hurwitz Pure & VQ both 15/15 (100%)",
    "Qwen/Qwen2.5-3B-Instruct": "36 layers · GQA 2 KV heads · 2.70× less ΔPPL than KIVI, -32% vs Hadamard-1D",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct": "24 layers · Llama MHA 32 KV heads · bias-free · 805 MB → 125.8 MB at 4K",
}

METHOD_META: dict[str, dict[str, str]] = {
    "fp16": {
        "label": "FP16 Baseline",
        "budget": "16.000 bpw (1.00×)",
        "accent": "#64748B",
        "desc": "Uncompressed float16 KV-cache reference.",
    },
    "group_nf2": {
        "label": "Group-NF2 (Lloyd-Max)",
        "budget": "2.500 bpw (6.40×)",
        "accent": "#94A3B8",
        "desc": "Per-token optimal 1D Gaussian Lloyd-Max, G=32, FP16 RMS scale.",
    },
    "kivi_2bit": {
        "label": "KIVI-2bit (ICML'24)",
        "budget": "2.500 bpw (6.40×)",
        "accent": "#DC2626",
        "desc": "Asymmetric min-max 2-bit, K per-channel / V per-token, G=64.",
    },
    "hadamard_1d_nf2_dualaxis": {
        "label": "Hadamard + 1D NF2 (Ablation)",
        "budget": "2.500 bpw (6.40×)",
        "accent": "#D97706",
        "desc": "Dual-Axis + centering + M_64 Hadamard + 1D Lloyd-Max + W.proj.",
    },
    "chargedbits_v2_pure_hurwitz": {
        "label": "ChargedBits-v2 Pure Hurwitz (0 VQ)",
        "budget": "2.500 bpw (6.40×)",
        "accent": "#0D9488",
        "desc": "Dual-Axis + M_64 + pure algebraic 256 Hurwitz quaternion lattice (D_4).",
    },
    "chargedbits_v2_dualaxis": {
        "label": "ChargedBits-v2 Hurwitz-4D VQ",
        "budget": "2.500 bpw (6.40×)",
        "accent": "#1D4ED8",
        "desc": "Dual-Axis + M_64 + Hurwitz-seeded 4D Gaussian VQ + W.proj + reversible LUT.",
    },
    "chargedbits_v2_pertoken": {
        "label": "ChargedBits-v2 Per-Token 4D",
        "budget": "2.500 bpw (6.40×)",
        "accent": "#7C3AED",
        "desc": "Immediate per-token 4D Hurwitz (hits 15/15 on bias-free SmolLM2-1.7B).",
    },
}

DEFAULT_METHODS = [
    "fp16",
    "kivi_2bit",
    "hadamard_1d_nf2_dualaxis",
    "chargedbits_v2_pure_hurwitz",
    "chargedbits_v2_dualaxis",
]

PRESET_PROMPTS: dict[str, tuple[str, str]] = {
    "Reading Comprehension (Helios-IV Observatory)": (
        "You are a factual research assistant. Answer using only facts explicitly stated in the passage.",
        (
            "Passage: In October 2021, the Cordillera High-Altitude Observatory commissioned its flagship "
            "4.2-meter infrared reflector, named Helios-IV, at an elevation of 3,840 meters in northern Chile. "
            "Led by astrophysicist Dr. Elena Morales, the commissioning team used an adaptive optics bench "
            "built in collaboration with Zurich Photonics Lab to suppress atmospheric turbulence. During its "
            "second survey season in March 2023, Helios-IV confirmed a temperate sub-Neptune exoplanet "
            "designated CHD-419b orbiting a red dwarf star every 18.6 Earth days at a distance of 47 light-years. "
            "Annual operating costs for the observatory are 6.8 million dollars, shared equally among four "
            "partner universities.\n\n"
            "Questions:\n"
            "1. What is the telescope's name, aperture, and elevation?\n"
            "2. Who led the commissioning team, and which exoplanet and orbital period did they confirm?\n"
            "3. How much does each partner university contribute per year?"
        ),
    ),
    "Technical Systems Explanation (2-bit KV-Cache)": (
        "You are a concise computer systems engineer writing clear, technically accurate explanations.",
        (
            "Context: During autoregressive decoding in decoder-only transformers, every attention layer "
            "stores past Key and Value tensors of shape [batch, num_kv_heads, seq_len, head_dim] in memory. "
            "Post-RoPE Key tensors exhibit persistent channel-wise mean offsets and heavy-tailed coordinate outliers.\n\n"
            "Task: In 3 crisp sentences, explain why naive per-token 2-bit KV quantization hurts accuracy "
            "and how centering plus orthogonal mixing before 4D lattice quantization preserves fidelity at 2.5 bpw."
        ),
    ),
    "Multi-Step Arithmetic Reasoning (Warehouse Crates)": (
        "You are a careful mathematical problem solver. Show brief steps and give the final answer.",
        (
            "A distribution warehouse packs supply kits across three shifts:\n"
            "- Morning: 8 hours at 45 kits/hour, 14 fail inspection.\n"
            "- Afternoon: 6 hours at 52 kits/hour, 9 fail inspection.\n"
            "- Night: 4 hours at 38 kits/hour, 5 fail inspection.\n\n"
            "Passing kits are packed into crates holding 24 kits each. "
            "How many full crates are packed and how many passing kits are left over?"
        ),
    ),
}

# Pre-warm ONLY lightweight non-CUDA assets at startup (disk cache + static audited JSON)
_RAW_HAYSTACK = HAYSTACK_PATH.read_text(encoding="utf-8") if HAYSTACK_PATH.exists() else ""
_AUDITED_DATA: dict[str, Any] = (
    json.loads(DATA_JSON_PATH.read_text(encoding="utf-8")) if DATA_JSON_PATH.exists() else {}
)

# Pre-download default 0.5B weights to disk cache (CPU/network only, ZERO CUDA calls!)
if os.environ.get("SPACE_ID"):
    try:
        snapshot_download(
            repo_id="Qwen/Qwen2.5-0.5B-Instruct",
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model"],
        )
    except Exception:
        pass


def _select_device_and_dtype() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.float32


def _load_model_for_run(model_id: str) -> tuple[Any, Any, torch.device, list[int]]:
    if model_id not in SUPPORTED_MODELS:
        model_id = SUPPORTED_MODELS[0]
    device, dtype = _select_device_and_dtype()
    local_dir = snapshot_download(
        repo_id=model_id,
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model"],
    )
    tokenizer = AutoTokenizer.from_pretrained(local_dir)
    model = AutoModelForCausalLM.from_pretrained(local_dir, dtype=dtype)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        model.generation_config.repetition_penalty = 1.0
    model.to(device)
    model.eval()
    haystack_ids = tokenizer.encode(_RAW_HAYSTACK, add_special_tokens=False)
    return model, tokenizer, device, haystack_ids


def _release_model(model: Any, device: torch.device) -> None:
    try:
        del model
    except Exception:
        pass
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _extract_eos_ids(model: Any, tokenizer: Any) -> list[int]:
    eos: list[int] = []
    for c in (
        getattr(model.generation_config, "eos_token_id", None),
        getattr(model.config, "eos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
    ):
        if isinstance(c, int) and c not in eos:
            eos.append(c)
        elif isinstance(c, (list, tuple)):
            for x in c:
                if isinstance(x, int) and x not in eos:
                    eos.append(x)
    return eos


def _build_two_stage_passkey(
    tokenizer: Any,
    haystack_ids: list[int],
    context_len: int,
    depth: float,
    passkey: str,
    sector: str = "H-04",
) -> tuple[list[int], list[int]]:
    sentinel = "<<<HAYSTACK_SLOT>>>"
    split_mark = "<<<QUERY_SPLIT>>>"
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise assistant. Read the document carefully and answer the "
                "question with only the exact six-digit passkey."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Document:\n\n{sentinel}{split_mark}\n\n"
                f"Question: What is the exact six-digit secret authorization passkey for "
                f"vault sector {sector}? Reply with only the six-digit code."
            ),
        },
    ]
    templated = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    doc_part, query_str = templated.split(split_mark, maxsplit=1)
    header_str, doc_tail_str = doc_part.split(sentinel, maxsplit=1)

    needle_str = (
        f"\n\nThe secret authorization passkey for vault sector {sector} is {passkey}. "
        f"Remember this exact six-digit code.\n\n"
    )
    h_ids = tokenizer.encode(header_str, add_special_tokens=False)
    n_ids = tokenizer.encode(needle_str, add_special_tokens=False)
    t_ids = tokenizer.encode(doc_tail_str, add_special_tokens=False)
    q_ids = tokenizer.encode(query_str, add_special_tokens=False)

    budget = context_len - len(h_ids) - len(n_ids) - len(t_ids)
    hay = (haystack_ids * ((budget // len(haystack_ids)) + 2))[:budget]
    before = max(0, min(budget, int(round(budget * depth))))
    doc_ids = h_ids + hay[:before] + n_ids + hay[before:budget] + t_ids
    assert len(doc_ids) == context_len
    return doc_ids, q_ids


def _rouge_l_f1(ref: str, cand: str) -> float:
    r = re.findall(r"[A-Za-z0-9]+", ref.lower())
    c = re.findall(r"[A-Za-z0-9]+", cand.lower())
    if not r and not c:
        return 1.0
    if not r or not c:
        return 0.0
    prev = [0] * (len(c) + 1)
    for ri in r:
        curr = [0] * (len(c) + 1)
        for j, cj in enumerate(c, start=1):
            curr[j] = prev[j - 1] + 1 if ri == cj else max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, rec = lcs / len(c), lcs / len(r)
    return (2.0 * p * rec) / (p + rec)


def _fmt_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024.0 * 1024.0):,.2f} MiB"
    return f"{num_bytes / 1024.0:,.1f} KiB"


@spaces.GPU(duration=90)
def run_live_retrieval(
    model_id: str,
    context_len: int,
    depth: float,
    passkey: str,
    selected_methods: list[str],
) -> tuple[str, str]:
    clean_key = re.sub(r"\D", "", str(passkey or ""))[:6]
    if len(clean_key) != 6:
        clean_key = "482917"
    if not selected_methods:
        selected_methods = list(DEFAULT_METHODS)

    model, tokenizer, device, haystack_ids = _load_model_for_run(model_id)
    try:
        eos_set = set(_extract_eos_ids(model, tokenizer))
        ctx_len = int(context_len)
        doc_ids, query_ids = _build_two_stage_passkey(tokenizer, haystack_ids, ctx_len, float(depth), clean_key)

        doc_t = torch.tensor([doc_ids], dtype=torch.long, device=device)
        query_t = torch.tensor([query_ids], dtype=torch.long, device=device)

        cards_html: list[str] = []
        hw_label = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
        audits_payload: dict[str, Any] = {
            "model": model_id,
            "device": hw_label,
            "document_tokens": ctx_len,
            "query_tokens": len(query_ids),
            "needle_depth": float(depth),
            "expected_passkey": clean_key,
            "methods": {},
        }

        for method in selected_methods:
            if method not in METHOD_META:
                continue
            meta = METHOD_META[method]
            cache = PhysicalQuantizedKVCache(method=method, group_size=64, flush_policy="post_return_flush")

            t0 = time.perf_counter()
            with torch.inference_mode():
                _ = model(input_ids=doc_t, cache=cache, use_cache=True)
                doc_audit = cache.audit_storage_bytes()
                doc_live = cache.inspect_live_tensors()

                q_out = model(input_ids=query_t, cache=cache, use_cache=True)
                next_tok = q_out.logits[:, -1:, :].argmax(dim=-1)
                gen_ids: list[int] = []
                for step in range(16):
                    tid = int(next_tok.item())
                    if tid in eos_set:
                        break
                    gen_ids.append(tid)
                    if step + 1 >= 16:
                        break
                    s_out = model(input_ids=next_tok, cache=cache, use_cache=True)
                    next_tok = s_out.logits[:, -1:, :].argmax(dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_s = time.perf_counter() - t0

            reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            hit = clean_key in reply
            badge_bg = "#DCFCE7" if hit else "#FEE2E2"
            badge_fg = "#166534" if hit else "#991B1B"
            badge_txt = "EXACT MATCH" if hit else "MISS"

            fp16_str = _fmt_bytes(int(doc_audit["fp16_reference_bytes"]))
            stored_str = _fmt_bytes(int(doc_audit["total_stored_bytes"]))
            bpw = doc_audit["effective_total_bpw"]
            ratio = doc_audit["compression_ratio_vs_fp16"]
            res_tok = doc_audit["residual_tokens_per_layer"]
            graph_ok = "PASS (0 hidden tensors)" if doc_live["passed"] and doc_live["storage_exact_match"] else "FAIL"

            cards_html.append(
                f"""
                <div style="border:1px solid #E2E8F0;border-left:5px solid {meta['accent']};border-radius:10px;
                            padding:14px 16px;margin-bottom:10px;background:#FFFFFF;">
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
                    <div>
                      <span style="font-weight:700;font-size:15px;color:#0F172A;">{html.escape(meta['label'])}</span>
                      <span style="margin-left:8px;font-size:12px;color:#475569;font-family:monospace;">{bpw:.3f} bpw · {ratio:.2f}×</span>
                    </div>
                    <span style="background:{badge_bg};color:{badge_fg};font-weight:700;font-size:12px;
                                 padding:3px 10px;border-radius:999px;letter-spacing:0.03em;">{badge_txt}</span>
                  </div>
                  <div style="margin-top:8px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
                              background:#F8FAFC;border:1px solid #E2E8F0;border-radius:6px;padding:8px 10px;
                              font-size:13.5px;color:#0F172A;">
                    Model reply: <strong>{html.escape(reply or '(empty)')}</strong>
                    <span style="color:#64748B;margin-left:10px;">(expected: {clean_key})</span>
                  </div>
                  <div style="margin-top:8px;font-size:12px;color:#475569;display:flex;gap:16px;flex-wrap:wrap;
                              font-variant-numeric:tabular-nums;">
                    <span>Document KV RAM: <strong>{stored_str}</strong> (FP16: {fp16_str})</span>
                    <span>Residual post-prefill: <strong>{res_tok} tok</strong></span>
                    <span>Live-tensor audit: <strong>{graph_ok}</strong></span>
                    <span>Time: <strong>{elapsed_s:.2f}s</strong></span>
                  </div>
                </div>
                """
            )

            audits_payload["methods"][method] = {
                "exact_match": hit,
                "reply": reply,
                "wall_time_s": round(elapsed_s, 3),
                "post_document_prefill_storage_audit": doc_audit,
                "post_document_prefill_live_tensor_audit": doc_live,
            }

        header = (
            f'<div style="font-size:13px;color:#334155;margin-bottom:12px;padding:10px 12px;'
            f'background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;">'
            f'<strong>Two-Stage Document-Cache Protocol ({html.escape(model_id)} on <code>{html.escape(hw_label)}</code>):</strong> '
            f'Stage 1 prefilled only the <strong>{ctx_len}-token</strong> WikiText-2 document (passkey <code>{clean_key}</code> '
            f'at depth <strong>{int(round(depth * 100))}%</strong>, zero question visible) and compressed 100.0% of the '
            f'KV-cache to physical <code>uint8 + fp16</code> bytes. Stage 2 then fed the {len(query_ids)}-token '
            f'question strictly against that compressed cache.</div>'
        )
        return header + "\n".join(cards_html), json.dumps(audits_payload, indent=2)
    finally:
        _release_model(model, device)


@spaces.GPU(duration=90)
def run_live_generation(
    model_id: str,
    preset_name: str,
    custom_prompt: str,
    max_new_tokens: int,
    selected_methods: list[str],
) -> tuple[str, str]:
    if not selected_methods:
        selected_methods = list(DEFAULT_METHODS)
    if "fp16" not in selected_methods:
        selected_methods = ["fp16"] + list(selected_methods)

    sys_prompt, user_prompt = PRESET_PROMPTS.get(preset_name, ("You are a helpful assistant.", ""))
    if custom_prompt and custom_prompt.strip():
        user_prompt = custom_prompt.strip()

    model, tokenizer, device, _ = _load_model_for_run(model_id)
    try:
        eos_ids = _extract_eos_ids(model, tokenizer)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos_ids[0] if eos_ids else 0)
        gen_cfg = GenerationConfig(
            do_sample=False,
            max_new_tokens=int(max_new_tokens),
            use_cache=True,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,
            pad_token_id=pad_id,
            eos_token_id=eos_ids if eos_ids else pad_id,
            bos_token_id=getattr(model.config, "bos_token_id", None),
        )

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        prompt_len = int(input_ids.shape[1])

        ordered = ["fp16"] + [m for m in selected_methods if m != "fp16" and m in METHOD_META]
        ref_ids: list[int] = []
        ref_txt = ""
        blocks_html: list[str] = []
        hw_label = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
        audit_out: dict[str, Any] = {
            "model": model_id,
            "device": hw_label,
            "prompt_tokens": prompt_len,
            "methods": {},
        }

        for method in ordered:
            meta = METHOD_META[method]
            cache = PhysicalQuantizedKVCache(method=method, group_size=64, flush_policy="post_return_flush")
            t0 = time.perf_counter()
            with torch.inference_mode():
                seq = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    cache=cache,
                    generation_config=gen_cfg,
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_s = time.perf_counter() - t0
            gen_ids = [int(x) for x in seq[0, prompt_len:].tolist()]
            gen_txt = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            audit = cache.audit_storage_bytes()
            live = cache.inspect_live_tensors()

            if method == "fp16":
                ref_ids = gen_ids
                ref_txt = gen_txt
                rouge = 1.0
                div_s = "reference"
            else:
                rouge = _rouge_l_f1(ref_txt, gen_txt)
                div = next((i for i, (a, b) in enumerate(zip(ref_ids, gen_ids)) if a != b), None)
                if div is None and len(ref_ids) != len(gen_ids):
                    div = min(len(ref_ids), len(gen_ids))
                div_s = "exact match" if div is None else f"tok@{div}"

            blocks_html.append(
                f"""
                <div style="border:1px solid #E2E8F0;border-left:5px solid {meta['accent']};border-radius:10px;
                            padding:14px 16px;margin-bottom:10px;background:#FFFFFF;">
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
                    <span style="font-weight:700;font-size:15px;color:#0F172A;">{html.escape(meta['label'])}</span>
                    <span style="font-size:12px;color:#334155;font-family:monospace;">
                      ROUGE-L: <strong>{rouge:.3f}</strong> · Div: <strong>{div_s}</strong> ·
                      Block: {audit['compressed_bpw']:.3f} bpw · Eff (w/ residual): {audit['effective_total_bpw']:.3f} bpw ·
                      {elapsed_s:.2f}s
                    </span>
                  </div>
                  <div style="margin-top:8px;white-space:pre-wrap;font-size:13.5px;line-height:1.5;
                              color:#1E293B;background:#F8FAFC;border:1px solid #E2E8F0;border-radius:6px;padding:10px 12px;">
{html.escape(gen_txt or '(empty)')}</div>
                </div>
                """
            )
            audit_out["methods"][method] = {
                "rouge_l_vs_fp16": round(rouge, 4),
                "first_divergence": div_s,
                "generated_tokens": len(gen_ids),
                "storage_audit": audit,
                "live_tensor_audit_passed": live["passed"] and live["storage_exact_match"],
            }

        note = (
            f'<div style="font-size:12.5px;color:#475569;margin-bottom:10px;">'
            f'Model: <strong>{html.escape(model_id)}</strong> on <code>{html.escape(hw_label)}</code> · '
            f'Prompt length: <strong>{prompt_len} tokens</strong> · Greedy decoding (<code>do_sample=False</code>) · '
            f'Uniform <code>post_return_flush</code> (KIVI Alg. 1 streaming, G=64) across all compressed methods.</div>'
        )
        return note + "\n".join(blocks_html), json.dumps(audit_out, indent=2)
    finally:
        _release_model(model, device)


def render_audited_trials(model_filter: str, method_filter: str) -> str:
    models_map = _AUDITED_DATA.get("models", {})
    if not models_map:
        return "<p>Audited dataset not bundled.</p>"

    model_keys = list(models_map.keys()) if model_filter == "All 4 Models" else [model_filter]
    rows: list[str] = []
    hits = 0
    total = 0

    for mk in model_keys:
        mdata = models_map.get(mk, {})
        ret_methods = mdata.get("retrieval", {}).get("methods", {})
        entry = ret_methods.get(method_filter)
        if not entry:
            continue
        for t in entry.get("trials", []):
            total += 1
            ok = bool(t.get("hit"))
            if ok:
                hits += 1
            badge_bg = "#DCFCE7" if ok else "#FEE2E2"
            badge_fg = "#166534" if ok else "#991B1B"
            status = "PASS" if ok else "MISS"
            rows.append(
                f"<tr>"
                f"<td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;font-weight:600;'>{html.escape(mk.split('/')[-1])}</td>"
                f"<td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;font-family:monospace;'>{t.get('L')}</td>"
                f"<td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;font-family:monospace;'>{int(round(float(t.get('d', 0)) * 100))}%</td>"
                f"<td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;font-family:monospace;'>{html.escape(str(t.get('expected', '')))}</td>"
                f"<td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;font-family:monospace;'>{html.escape(str(t.get('reply', ''))[:42])}</td>"
                f"<td style='padding:6px 10px;border-bottom:1px solid #E2E8F0;'>"
                f"<span style='background:{badge_bg};color:{badge_fg};font-weight:700;font-size:11px;padding:2px 8px;border-radius:999px;'>{status}</span></td>"
                f"</tr>"
            )

    pct = (100.0 * hits / total) if total else 0.0
    label = METHOD_META.get(method_filter, {}).get("label", method_filter)
    summary = (
        f"<div style='margin-bottom:10px;padding:10px 14px;background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;font-size:13.5px;'>"
        f"<strong>{html.escape(label)}</strong> · Scope: <strong>{html.escape(model_filter)}</strong> · "
        f"Exact Match: <strong>{hits}/{total} ({pct:.1f}%)</strong> at exact <code>2.500 bpw</code> (100% document KV compressed before query).</div>"
    )
    table = (
        "<div style='overflow-x:auto;border:1px solid #E2E8F0;border-radius:8px;background:#FFFFFF;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:13px;text-align:left;'>"
        "<thead><tr style='background:#F1F5F9;color:#334155;'>"
        "<th style='padding:8px 10px;'>Model</th><th style='padding:8px 10px;'>Ctx</th>"
        "<th style='padding:8px 10px;'>Depth</th><th style='padding:8px 10px;'>Passkey</th>"
        "<th style='padding:8px 10px;'>Verbatim Model Reply</th><th style='padding:8px 10px;'>Result</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )
    return summary + table


def _load_preset_text(preset_name: str) -> str:
    return PRESET_PROMPTS.get(preset_name, ("", ""))[1]


def _model_note(model_id: str) -> str:
    return f"*{MODEL_NOTES.get(model_id, '')}*"


def _random_passkey() -> str:
    return f"{random.randint(100000, 999999)}"


CUSTOM_CSS = """
.gradio-container { max-width: 1160px !important; margin: 0 auto !important; }
footer { opacity: 0.75; }
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Hurwitz-4D 2.5-bpw Physical KV-Cache Compression") as demo:
        gr.Markdown(
            """
# Hurwitz-4D Physical KV-Cache Compression (`2.500 bpw` · `6.40×` vs. FP16)

Live **ZeroGPU (`float16` CUDA)** benchmark for unconditional, zero-shot, byte-exact **physical KV-cache compression** (`torch.uint8` packed codes + `torch.float16` metadata, zero hidden FP32/FP16 historical tensors) using 4D Hurwitz integer quaternion lattices ($D_4$) and incoherent Walsh-Hadamard mixing — compared against **`KIVI-2bit`** (ICML 2024) and a controlled **`Hadamard + 1D NF2`** ablation at identical `2.500 bpw`.

**[Preprint PDF (13p)](https://diegosaid.com/papers/hurwitz-4d-kv-cache-2026.pdf)** · **[GitHub Repo (MIT, 167 Tests)](https://github.com/redcpp/hurwitz-kv-chargedbits)** · **[Red-Team Audit (`APPROVED`)](https://github.com/redcpp/hurwitz-kv-chargedbits/blob/main/audit/RED_TEAM_AUDIT.md)** · **[diegosaid.com](https://diegosaid.com)**

> *Tip:* Live tabs run on **Hugging Face ZeroGPU** (sign in with a free HF account for higher daily GPU quota). Tabs 3 & 4 browse all 60 pre-audited trials and 4-model charts instantaneously with zero GPU usage. Reference PyTorch storage proves exact RAM budget and numerical fidelity; a fused Triton/Metal attention kernel is the next step for decode speedup.
            """
        )

        with gr.Tabs():
            with gr.Tab("1. Live GPU Passkey Retrieval (1K–4K, 2.500 bpw)"):
                with gr.Row():
                    model_ret = gr.Dropdown(
                        choices=SUPPORTED_MODELS,
                        value=SUPPORTED_MODELS[0],
                        label="Real Hugging Face Model (Live FP16 GPU Inference)",
                        scale=2,
                    )
                    ctx_len = gr.Radio(
                        choices=[512, 1024, 2048, 4096],
                        value=1024,
                        label="Document Context Length (exact multiple of 64)",
                        scale=2,
                    )
                model_ret_note = gr.Markdown(_model_note(SUPPORTED_MODELS[0]))
                with gr.Row():
                    depth = gr.Slider(
                        minimum=0.10,
                        maximum=0.90,
                        step=0.10,
                        value=0.50,
                        label="Passkey Depth in WikiText-2 Document",
                        scale=2,
                    )
                    passkey_in = gr.Textbox(
                        value="482917",
                        label="6-Digit Passkey Needle",
                        max_lines=1,
                        scale=2,
                    )
                    rand_btn = gr.Button("Randomize", scale=1)
                methods_ret = gr.CheckboxGroup(
                    choices=list(METHOD_META.keys()),
                    value=DEFAULT_METHODS,
                    label="KV-Cache Methods to Compare Live (all compressed = exact 2.500 bpw / 6.40×)",
                )
                run_ret_btn = gr.Button("Run Live 2.5-bpw Retrieval on GPU", variant="primary")
                ret_cards = gr.HTML(label="Live Results")
                with gr.Accordion("Raw Physical Byte & Live-Tensor Graph Audit (JSON)", open=False):
                    ret_json = gr.Code(language="json")

                model_ret.change(fn=_model_note, inputs=model_ret, outputs=model_ret_note)
                rand_btn.click(fn=_random_passkey, outputs=passkey_in)
                run_ret_btn.click(
                    fn=run_live_retrieval,
                    inputs=[model_ret, ctx_len, depth, passkey_in, methods_ret],
                    outputs=[ret_cards, ret_json],
                )

            with gr.Tab("2. Live GPU Side-by-Side Generation"):
                with gr.Row():
                    model_gen = gr.Dropdown(
                        choices=SUPPORTED_MODELS,
                        value=SUPPORTED_MODELS[0],
                        label="Real Hugging Face Model",
                        scale=2,
                    )
                    preset_dd = gr.Dropdown(
                        choices=list(PRESET_PROMPTS.keys()),
                        value=list(PRESET_PROMPTS.keys())[0],
                        label="Prompt Preset",
                        scale=2,
                    )
                    max_tok = gr.Slider(32, 192, value=96, step=32, label="Max New Tokens (Greedy)", scale=1)
                model_gen_note = gr.Markdown(_model_note(SUPPORTED_MODELS[0]))
                prompt_box = gr.Textbox(
                    value=_load_preset_text(list(PRESET_PROMPTS.keys())[0]),
                    lines=6,
                    label="User Prompt (editable)",
                )
                methods_gen = gr.CheckboxGroup(
                    choices=list(METHOD_META.keys()),
                    value=DEFAULT_METHODS,
                    label="KV-Cache Methods to Compare Side-by-Side",
                )
                run_gen_btn = gr.Button("Generate Side-by-Side on GPU", variant="primary")
                gen_html = gr.HTML(label="Side-by-Side Outputs")
                with gr.Accordion("Raw Byte Audit & Metrics (JSON)", open=False):
                    gen_json = gr.Code(language="json")

                model_gen.change(fn=_model_note, inputs=model_gen, outputs=model_gen_note)
                preset_dd.change(fn=_load_preset_text, inputs=preset_dd, outputs=prompt_box)
                run_gen_btn.click(
                    fn=run_live_generation,
                    inputs=[model_gen, preset_dd, prompt_box, max_tok, methods_gen],
                    outputs=[gen_html, gen_json],
                )

            with gr.Tab("3. Audited 4-Model Scaling Results"):
                gr.Markdown(
                    """
### Audited Scaling Curve (`Qwen2.5-0.5B / 1.5B / 3B` + `SmolLM2-1.7B` Llama)

All canonical benchmarks executed on Apple M4 MPS (`float16`, `torch 2.16.0`, `transformers 5.27.1`) with exact `2.500 bpw` (`6.40×` vs. FP16) physical storage verified by `inspect_live_tensors()`. Full canonical JSON: [`results/benchmark_results_audited.json`](https://github.com/redcpp/hurwitz-kv-chargedbits/blob/main/results/benchmark_results_audited.json).

- **Long-Context Passkey Retrieval (`1K–4K`, 60 total trials across 4 models):**
  `FP16` **100.0% (60/60)** · `ChargedBits-v2 Hurwitz-4D VQ` **83.3% (50/60)** · `ChargedBits-v2 Pure Hurwitz (0 VQ)` **81.7% (49/60)** · `Hadamard + 1D NF2 (ablation)` **68.3% (41/60)** · `KIVI-2bit (ICML'24)` **50.0% (30/60)** · `Group-INT2` / `Group-NF2` **0.0% (0/60)**.
- **Cross-Architecture Proof (`SmolLM2-1.7B`, Llama, `attention_bias=False`, 32 MHA KV heads, `805.3 MB → 125.8 MB` at 4K):**
  `ChargedBits-v2` cuts WikiText-2 `c1..15` `ΔPPL` by `2.37×` vs. `KIVI-2bit` and `-11.9%` further on top of `Hadamard + 1D NF2`; on 1K–4K retrieval, `Pure Hurwitz` scores `10/15 (66.7%)` and `PerToken Hurwitz-4D` hits `15/15 (100%)` vs. `KIVI` `3/15 (20.0%)` and `Hadamard + 1D` `5/15 (33.3%)`.
                    """
                )
                hero_img = APP_DIR / "assets" / "x_hero_card.png"
                if hero_img.exists():
                    gr.Image(value=str(hero_img), label="Executive Summary Card (4 Models, Exact 2.500 bpw)", interactive=False)
                ppl_img = APP_DIR / "assets" / "ppl_and_ablation.png"
                ret_img = APP_DIR / "assets" / "long_context_retrieval.png"
                if ppl_img.exists():
                    gr.Image(value=str(ppl_img), label="WikiText-2 ΔPPL & KL Ablation (chunks 1..15)", interactive=False)
                if ret_img.exists():
                    gr.Image(value=str(ret_img), label="Long-Context Passkey Retrieval (1K–4K, 60 Trials)", interactive=False)

            with gr.Tab("4. Audited 60-Trial Verbatim Explorer (Instant)"):
                with gr.Row():
                    exp_model = gr.Dropdown(
                        choices=["All 4 Models"] + SUPPORTED_MODELS,
                        value="All 4 Models",
                        label="Filter Model",
                    )
                    exp_method = gr.Dropdown(
                        choices=list(METHOD_META.keys()),
                        value="chargedbits_v2_pure_hurwitz",
                        label="Filter Method (2.500 bpw)",
                    )
                exp_table = gr.HTML(value=render_audited_trials("All 4 Models", "chargedbits_v2_pure_hurwitz"))
                exp_model.change(fn=render_audited_trials, inputs=[exp_model, exp_method], outputs=exp_table)
                exp_method.change(fn=render_audited_trials, inputs=[exp_model, exp_method], outputs=exp_table)

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"), css=CUSTOM_CSS)
