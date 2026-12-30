"""End-to-end physical KV-cache benchmark harness on Qwen2.5-Instruct models.

Implements three independently audited benchmark suites:
1. ``eval_wikitext2_perplexity``:
   - Track A (``strict_per_token_r0``, ``flush_policy="immediate"``): 100.0% compressed
     at exact 2.500 bpw (6.40x vs FP16), zero FP16 residual tokens ever.
   - Track B (``causal_streaming_c64``, ``flush_policy="post_return_flush"``, chunk=64):
     100% causally airtight chunked streaming across ALL methods (including per-channel K
     dual-axis baselines ``kivi_2bit``, ``chargedbits_v2_pure_hurwitz``,
     ``chargedbits_v2_dualaxis``), scoring every token 1..W-1 in float64 + per-token
     KL divergence vs FP16 + top-1 agreement + live-tensor byte audits per window.
2. ``eval_long_context_retrieval``:
   - Passkey / Needle-in-a-Haystack over real WikiText-2 validation prose at exact
     prompt lengths ``L in {1024, 2048, 4096}`` (exact multiples of 64) and 5 depths
     ``[0.10, 0.30, 0.50, 0.70, 0.90]``.
   - Audits exact physical KV-cache bytes IMMEDIATELY after prefill (verifying
     ``effective_total_bpw == 2.500`` and ``residual_tokens_per_layer == 0`` for all
     compressed methods), then greedily decodes the 6-digit passkey.
3. ``eval_side_by_side_generation``:
   - Deterministic greedy generation (``do_sample=False`` via ``model.generate(..., cache=cache)``)
     on 3 structured English prompts (technical explanation, multi-step arithmetic reasoning,
     reading comprehension extraction), reporting verbatim outputs, exact first-divergence
     token index vs FP16, position-wise token exact match %, ROUGE-L F1 vs FP16, and
     transparently audited compressed + residual cache bytes.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

import datasets
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .kv_cache import FlushPolicy, PhysicalQuantizedKVCache
from .primitives import (
    CODEBOOK_HURWITZ4D_PATH,
    CODEBOOK_HURWITZ4D_SHA256,
    enumerate_hurwitz_256_pure,
    get_hurwitz_4d_vq_codebook,
)
from .quantizers import _get_device_assets

DEFAULT_MODELS: tuple[str, ...] = (
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
)

TRACK_A_METHODS: tuple[str, ...] = (
    "fp16",
    "group_int2",
    "group_nf2",
    "chargedbits_v0",
    "chargedbits_v2_pertoken",
)

TRACK_B_METHODS: tuple[str, ...] = (
    "fp16",
    "group_int2",
    "group_nf2",
    "kivi_2bit",
    "hadamard_1d_nf2_dualaxis",
    "chargedbits_v0",
    "chargedbits_v2_pertoken",
    "chargedbits_v2_pure_hurwitz",
    "chargedbits_v2_dualaxis",
)

RETRIEVAL_METHODS: tuple[str, ...] = (
    "fp16",
    "group_int2",
    "group_nf2",
    "kivi_2bit",
    "hadamard_1d_nf2_dualaxis",
    "chargedbits_v0",
    "chargedbits_v2_pertoken",
    "chargedbits_v2_pure_hurwitz",
    "chargedbits_v2_dualaxis",
)

GENERATION_METHODS: tuple[str, ...] = (
    "fp16",
    "group_int2",
    "group_nf2",
    "kivi_2bit",
    "hadamard_1d_nf2_dualaxis",
    "chargedbits_v0",
    "chargedbits_v2_pure_hurwitz",
    "chargedbits_v2_dualaxis",
)


# ---------------------------------------------------------------------------
# Device, Model & Environment Utilities
# ---------------------------------------------------------------------------


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Select the active compute device (prefers MPS on Apple Silicon, then CUDA, then CPU)."""
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    """Synchronize accelerator streams for accurate wall-clock timing."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def empty_device_cache(device: torch.device) -> None:
    """Run Python GC and release accelerator allocator caches."""
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _safe_sysctl(key: str) -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return None


def _safe_git_commit(cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return None


def collect_environment_metadata(
    device: torch.device,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Collect hardware, software, git, and deterministic codebook provenance metadata."""
    vq_cb = np.asarray(get_hurwitz_4d_vq_codebook(), dtype=np.float64)
    pure_cb = np.asarray(enumerate_hurwitz_256_pure(), dtype=np.float64)
    vq_raw_sha256 = hashlib.sha256(vq_cb.tobytes()).hexdigest()
    vq_npy_sha256 = hashlib.sha256(CODEBOOK_HURWITZ4D_PATH.read_bytes()).hexdigest()
    pure_raw_sha256 = hashlib.sha256(pure_cb.tobytes()).hexdigest()

    # Measure exact O(1) read-only constant lookup tables shared across all layers/batches/tokens
    assets = _get_device_assets(torch.device("cpu"))
    asset_breakdown = {
        k: int(v.numel() * v.element_size())
        for k, v in vars(assets).items()
        if isinstance(v, torch.Tensor)
    }
    dualaxis_fundamental_bytes = (
        asset_breakdown["m_had"]
        + asset_breakdown["cb_vq"]
        + asset_breakdown["lut8"]
        + asset_breakdown["inv_lut8"]
    )
    total_device_assets_bytes = int(sum(asset_breakdown.values()))

    ram_raw = _safe_sysctl("hw.memsize")
    ram_gb = round(int(ram_raw) / (1024**3), 2) if ram_raw and ram_raw.isdigit() else None

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": _safe_sysctl("machdep.cpu.brand_string") or platform.processor(),
        "ram_gb": ram_gb,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "datasets_version": datasets.__version__,
        "numpy_version": np.__version__,
        "device": str(device),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "git_commit": _safe_git_commit(repo_root),
        "codebook_sha256": {
            "hurwitz_4d_vq_npy_file_sha256": vq_npy_sha256,
            "hurwitz_4d_vq_npy_expected_sha256": CODEBOOK_HURWITZ4D_SHA256,
            "hurwitz_4d_vq_256x4_f64": vq_raw_sha256,
            "hurwitz_256_pure_256x4_f64": pure_raw_sha256,
        },
        "static_o1_constants_bytes": {
            "note": "Read-only O(1) lookup tables shared across all layers, heads, batch elements, and sequence lengths (not per-token KV storage).",
            "chargedbits_v2_dualaxis_fundamental_bytes": dualaxis_fundamental_bytes,
            "all_methods_cached_device_assets_bytes": total_device_assets_bytes,
            "breakdown_by_tensor": asset_breakdown,
        },
    }


def load_model_and_tokenizer(
    model_id: str,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> tuple[Any, Any]:
    """Load a Qwen2.5 causal LM and tokenizer cleanly for deterministic FP16 inference."""
    if dtype is None:
        dtype = torch.float16 if device.type in ("mps", "cuda") else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    # Clear Qwen2.5's default sampling flags so greedy decoding emits zero warnings.
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        model.generation_config.repetition_penalty = 1.0
    model.to(device)
    model.eval()
    return model, tokenizer


def _extract_eos_token_ids(model: Any, tokenizer: Any) -> list[int]:
    eos_ids: list[int] = []
    for candidate in (
        getattr(model.generation_config, "eos_token_id", None),
        getattr(model.config, "eos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
    ):
        if isinstance(candidate, int):
            if candidate not in eos_ids:
                eos_ids.append(candidate)
        elif isinstance(candidate, (list, tuple)):
            for cid in candidate:
                if isinstance(cid, int) and cid not in eos_ids:
                    eos_ids.append(cid)
    return eos_ids


def _build_greedy_generation_config(
    model: Any,
    tokenizer: Any,
    max_new_tokens: int,
) -> GenerationConfig:
    """Construct a warning-free deterministic greedy ``GenerationConfig``."""
    eos_ids = _extract_eos_token_ids(model, tokenizer)
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (eos_ids[0] if eos_ids else 0)
    )
    bos_id = getattr(model.config, "bos_token_id", None)
    return GenerationConfig(
        do_sample=False,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=1.0,
        pad_token_id=pad_id,
        eos_token_id=eos_ids if eos_ids else pad_id,
        bos_token_id=bos_id,
    )


def load_wikitext2_tokens(
    tokenizer: Any,
    min_tokens: int,
    split: Literal["test", "validation"] = "test",
) -> list[int]:
    """Deterministically tokenize contiguous real English WikiText-2 text without truncation warnings."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    # Accumulate non-empty lines into moderate character chunks so we never exceed
    # tokenizer.model_max_length while keeping natural contiguous paragraphs.
    collected_tokens: list[int] = []
    char_buffer: list[str] = []
    char_count = 0
    chunk_char_limit = 16_000

    for row in ds:
        text = row["text"]
        if not text or not text.strip():
            continue
        char_buffer.append(text)
        char_count += len(text)
        if char_count >= chunk_char_limit:
            block = "\n".join(char_buffer)
            collected_tokens.extend(tokenizer.encode(block, add_special_tokens=False))
            char_buffer.clear()
            char_count = 0
            if len(collected_tokens) >= min_tokens:
                break

    if char_buffer and len(collected_tokens) < min_tokens:
        block = "\n".join(char_buffer)
        collected_tokens.extend(tokenizer.encode(block, add_special_tokens=False))

    if len(collected_tokens) < min_tokens:
        raise RuntimeError(
            f"WikiText-2 split={split!r} yielded only {len(collected_tokens)} tokens, "
            f"fewer than requested min_tokens={min_tokens}."
        )
    return collected_tokens


# ---------------------------------------------------------------------------
# Text Fidelity Metrics
# ---------------------------------------------------------------------------


def compute_first_divergence(ref_ids: Sequence[int], cand_ids: Sequence[int]) -> int | None:
    """Return 0-based index of the first differing generated token, or ``None`` if identical."""
    min_len = min(len(ref_ids), len(cand_ids))
    for i in range(min_len):
        if ref_ids[i] != cand_ids[i]:
            return i
    if len(ref_ids) != len(cand_ids):
        return min_len
    return None


def compute_token_exact_match_pct(ref_ids: Sequence[int], cand_ids: Sequence[int]) -> float:
    """Position-wise exact token match percentage against FP16 reference."""
    denom = max(len(ref_ids), len(cand_ids))
    if denom == 0:
        return 100.0
    matches = sum(1 for a, b in zip(ref_ids, cand_ids) if a == b)
    return round((100.0 * matches) / denom, 4)


def _tokenize_rouge_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", text.lower())


def compute_rouge_l_f1(reference: str, candidate: str) -> float:
    """Exact LCS-based ROUGE-L F1 score (0.0 .. 1.0) with zero external dependencies."""
    ref_tokens = _tokenize_rouge_words(reference)
    cand_tokens = _tokenize_rouge_words(candidate)
    if not ref_tokens and not cand_tokens:
        return 1.0
    if not ref_tokens or not cand_tokens:
        return 0.0

    # Space-optimized O(min(m, n)) DP for Longest Common Subsequence length.
    m, n = len(ref_tokens), len(cand_tokens)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        ri = ref_tokens[i - 1]
        for j in range(1, n + 1):
            if ri == cand_tokens[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec = lcs / n
    rec = lcs / m
    return round((2.0 * prec * rec) / (prec + rec), 6)


# ---------------------------------------------------------------------------
# Benchmark 1: WikiText-2 Causal Perplexity & KL Divergence vs FP16
# ---------------------------------------------------------------------------


def _score_window_chunked(
    model: Any,
    window_ids: torch.Tensor,
    method: str,
    flush_policy: FlushPolicy,
    chunk_size: int,
    device: torch.device,
    ref_log_probs_chunks: list[torch.Tensor] | None = None,
    ref_argmax_chunks: list[torch.Tensor] | None = None,
    capture_reference: bool = False,
) -> dict[str, Any]:
    """Score one contiguous window of length ``W`` in chunks of ``chunk_size``.

    Scores EVERY predicted position ``1 .. W-1`` (including chunk boundaries where
    the last logit of chunk ``c`` predicts the first token of chunk ``c + 1``) and
    accumulates NLL and KL divergence in ``float64``.
    """
    window_len = int(window_ids.shape[1])
    if window_len % chunk_size != 0:
        raise ValueError(f"window_len ({window_len}) must be a multiple of chunk_size ({chunk_size}).")
    n_chunks = window_len // chunk_size

    cache = PhysicalQuantizedKVCache(
        method=method,
        group_size=chunk_size,
        flush_policy=flush_policy,
    )

    nll_sum_f64 = 0.0
    kl_sum_f64 = 0.0
    top1_matches = 0
    total_predicted = 0

    # Separate tracking for chunks c >= 1 (excludes cold-start Chunk 0 which has 0 prior cache)
    comp_nll_sum_f64 = 0.0
    comp_kl_sum_f64 = 0.0
    comp_top1_matches = 0
    comp_total_predicted = 0

    captured_log_probs: list[torch.Tensor] = []
    captured_argmax: list[torch.Tensor] = []

    sync_device(device)
    t0 = time.perf_counter()

    with torch.no_grad():
        for c in range(n_chunks):
            start = c * chunk_size
            end = start + chunk_size
            chunk_ids = window_ids[:, start:end]

            outputs = model(input_ids=chunk_ids, cache=cache, use_cache=True)
            logits = outputs.logits[0]  # [chunk_size, vocab]

            if end < window_len:
                # All `chunk_size` positions predict tokens [start+1 .. end]
                pred_logits = logits
                targets = window_ids[0, start + 1 : end + 1]
            else:
                # Final chunk: last position has no next target inside window
                pred_logits = logits[:-1]
                targets = window_ids[0, start + 1 : end]

            m = int(targets.shape[0])
            log_q = F.log_softmax(pred_logits.to(torch.float32), dim=-1)
            nll_per_tok = F.nll_loss(log_q, targets, reduction="none")
            chunk_nll = float(nll_per_tok.detach().cpu().to(torch.float64).sum().item())
            nll_sum_f64 += chunk_nll
            total_predicted += m

            pred_argmax = log_q.argmax(dim=-1)
            chunk_kl = 0.0
            chunk_top1 = 0

            if capture_reference:
                captured_log_probs.append(log_q.detach().cpu())
                captured_argmax.append(pred_argmax.detach().cpu())
                chunk_top1 = m
            elif ref_log_probs_chunks is not None and ref_argmax_chunks is not None:
                log_p = ref_log_probs_chunks[c].to(log_q.device)
                p = torch.exp(log_p)
                kl_per_tok = torch.sum(p * (log_p - log_q), dim=-1).clamp_min(0.0)
                chunk_kl = float(kl_per_tok.detach().cpu().to(torch.float64).sum().item())
                ref_top1 = ref_argmax_chunks[c].to(pred_argmax.device)
                chunk_top1 = int((pred_argmax == ref_top1).sum().item())
                del log_p, p, kl_per_tok, ref_top1

            kl_sum_f64 += chunk_kl
            top1_matches += chunk_top1

            if c >= 1:
                comp_nll_sum_f64 += chunk_nll
                comp_kl_sum_f64 += chunk_kl
                comp_top1_matches += chunk_top1
                comp_total_predicted += m

            del outputs, logits, pred_logits, log_q, nll_per_tok, pred_argmax

    sync_device(device)
    elapsed_s = time.perf_counter() - t0

    storage_audit = cache.audit_storage_bytes()
    live_audit = cache.inspect_live_tensors()

    # Enforce strict physical invariants on every window!
    if method != "fp16":
        if storage_audit["residual_tokens_per_layer"] != 0:
            raise AssertionError(
                f"Expected 0 residual tokens at end of window for {method} ({flush_policy}), "
                f"got {storage_audit['residual_tokens_per_layer']}."
            )
        if abs(storage_audit["effective_total_bpw"] - 2.500) > 1e-6:
            raise AssertionError(
                f"Expected exact 2.500 bpw for {method} ({flush_policy}), "
                f"got {storage_audit['effective_total_bpw']}."
            )

    del cache

    return {
        "nll_sum_f64": nll_sum_f64,
        "kl_sum_f64": kl_sum_f64,
        "top1_matches": top1_matches,
        "total_predicted": total_predicted,
        "comp_nll_sum_f64": comp_nll_sum_f64,
        "comp_kl_sum_f64": comp_kl_sum_f64,
        "comp_top1_matches": comp_top1_matches,
        "comp_total_predicted": comp_total_predicted,
        "wall_time_s": elapsed_s,
        "storage_audit": storage_audit,
        "live_tensor_audit": live_audit,
        "captured_log_probs": captured_log_probs if capture_reference else None,
        "captured_argmax": captured_argmax if capture_reference else None,
    }


def eval_wikitext2_perplexity(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    window_len: int = 1024,
    num_windows: int = 4,
    chunk_size: int = 64,
    track_a_methods: Sequence[str] = TRACK_A_METHODS,
    track_b_methods: Sequence[str] = TRACK_B_METHODS,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate WikiText-2 test perplexity & KL(p_fp16 || p_quant) across Track A and Track B.

    - Track A (``strict_per_token_r0``, ``flush_policy="immediate"``): 100.0% of tokens
      compressed immediately at exact 2.500 bpw (zero FP16 residual tokens ever).
    - Track B (``causal_streaming_c64``, ``flush_policy="post_return_flush"``): 100%
      causally airtight streaming comparison across per-token AND dual-axis methods.
    """
    if window_len % chunk_size != 0:
        raise ValueError(f"window_len ({window_len}) must be divisible by chunk_size ({chunk_size}).")

    total_tokens = window_len * num_windows
    all_tokens = load_wikitext2_tokens(tokenizer, min_tokens=total_tokens, split="test")
    windows = [
        torch.tensor(
            all_tokens[w * window_len : (w + 1) * window_len],
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)
        for w in range(num_windows)
    ]

    tracks_spec: dict[str, tuple[FlushPolicy, list[str]]] = {
        "track_a_strict_per_token_r0": ("immediate", list(track_a_methods)),
        "track_b_causal_streaming_c64": ("post_return_flush", list(track_b_methods)),
    }

    # Accumulators keyed by (track_name, method)
    accum: dict[tuple[str, str], dict[str, Any]] = {}
    for track_name, (_, methods) in tracks_spec.items():
        for m in methods:
            accum[(track_name, m)] = {
                "nll_sum_f64": 0.0,
                "kl_sum_f64": 0.0,
                "top1_matches": 0,
                "total_predicted": 0,
                "comp_nll_sum_f64": 0.0,
                "comp_kl_sum_f64": 0.0,
                "comp_top1_matches": 0,
                "comp_total_predicted": 0,
                "wall_time_s": 0.0,
                "window_audits": [],
            }

    # Run window-by-window so only ONE window's FP16 reference log-probs lives in CPU RAM at a time.
    for w_idx, window_ids in enumerate(windows):
        if verbose:
            print(f"  [WikiText-2] Window {w_idx + 1}/{num_windows} (len={window_len}, chunk={chunk_size})")

        # Run shared FP16 reference once for this window
        fp16_res = _score_window_chunked(
            model=model,
            window_ids=window_ids,
            method="fp16",
            flush_policy="post_return_flush",
            chunk_size=chunk_size,
            device=device,
            capture_reference=True,
        )
        ref_log_probs = fp16_res["captured_log_probs"]
        ref_argmax = fp16_res["captured_argmax"]
        assert ref_log_probs is not None and ref_argmax is not None

        for track_name, (policy, methods) in tracks_spec.items():
            for method in methods:
                if method == "fp16":
                    res = fp16_res
                    storage_audit = {**res["storage_audit"], "flush_policy": policy}
                else:
                    res = _score_window_chunked(
                        model=model,
                        window_ids=window_ids,
                        method=method,
                        flush_policy=policy,
                        chunk_size=chunk_size,
                        device=device,
                        ref_log_probs_chunks=ref_log_probs,
                        ref_argmax_chunks=ref_argmax,
                        capture_reference=False,
                    )
                    storage_audit = res["storage_audit"]

                bucket = accum[(track_name, method)]
                bucket["nll_sum_f64"] += res["nll_sum_f64"]
                bucket["kl_sum_f64"] += res["kl_sum_f64"]
                bucket["top1_matches"] += res["top1_matches"]
                bucket["total_predicted"] += res["total_predicted"]
                bucket["comp_nll_sum_f64"] += res["comp_nll_sum_f64"]
                bucket["comp_kl_sum_f64"] += res["comp_kl_sum_f64"]
                bucket["comp_top1_matches"] += res["comp_top1_matches"]
                bucket["comp_total_predicted"] += res["comp_total_predicted"]
                bucket["wall_time_s"] += res["wall_time_s"]
                bucket["window_audits"].append(
                    {
                        "window_idx": w_idx,
                        "window_ppl": round(math.exp(res["nll_sum_f64"] / res["total_predicted"]), 6),
                        "window_kl": round(res["kl_sum_f64"] / res["total_predicted"], 6),
                        "window_compressed_chunks_ppl": round(
                            math.exp(res["comp_nll_sum_f64"] / res["comp_total_predicted"]), 6
                        )
                        if res["comp_total_predicted"] > 0
                        else None,
                        "window_compressed_chunks_kl": round(
                            res["comp_kl_sum_f64"] / res["comp_total_predicted"], 6
                        )
                        if res["comp_total_predicted"] > 0
                        else None,
                        "storage_audit": storage_audit,
                        "live_tensor_audit": res["live_tensor_audit"],
                    }
                )

        del ref_log_probs, ref_argmax, fp16_res
        empty_device_cache(device)

    # Finalize metrics per track
    tracks_output: dict[str, Any] = {}
    for track_name, (policy, methods) in tracks_spec.items():
        fp16_bucket = accum.get((track_name, "fp16"))
        fp16_ppl = (
            math.exp(fp16_bucket["nll_sum_f64"] / fp16_bucket["total_predicted"])
            if fp16_bucket is not None and fp16_bucket["total_predicted"] > 0
            else None
        )
        fp16_comp_ppl = (
            math.exp(fp16_bucket["comp_nll_sum_f64"] / fp16_bucket["comp_total_predicted"])
            if fp16_bucket is not None and fp16_bucket["comp_total_predicted"] > 0
            else None
        )

        methods_out: dict[str, Any] = {}
        for method in methods:
            b = accum[(track_name, method)]
            n_pred = b["total_predicted"]
            mean_nll = b["nll_sum_f64"] / n_pred
            ppl = math.exp(mean_nll)
            mean_kl = b["kl_sum_f64"] / n_pred
            top1_agree = b["top1_matches"] / n_pred
            delta_ppl = (ppl - fp16_ppl) if fp16_ppl is not None else None
            rel_ppl_pct = ((100.0 * delta_ppl / fp16_ppl) if (fp16_ppl and delta_ppl is not None) else None)

            c_pred = b["comp_total_predicted"]
            comp_ppl = math.exp(b["comp_nll_sum_f64"] / c_pred) if c_pred > 0 else None
            comp_kl = (b["comp_kl_sum_f64"] / c_pred) if c_pred > 0 else None
            comp_top1 = (b["comp_top1_matches"] / c_pred) if c_pred > 0 else None
            comp_delta_ppl = (
                (comp_ppl - fp16_comp_ppl)
                if (comp_ppl is not None and fp16_comp_ppl is not None)
                else None
            )
            comp_rel_ppl_pct = (
                (100.0 * comp_delta_ppl / fp16_comp_ppl)
                if (fp16_comp_ppl and comp_delta_ppl is not None)
                else None
            )

            last_window = b["window_audits"][-1]

            methods_out[method] = {
                "method": method,
                "flush_policy": policy,
                "ppl": round(ppl, 6),
                "delta_ppl_vs_fp16": round(delta_ppl, 6) if delta_ppl is not None else None,
                "rel_ppl_increase_pct": round(rel_ppl_pct, 4) if rel_ppl_pct is not None else None,
                "mean_nll": round(mean_nll, 6),
                "mean_kl_vs_fp16": round(mean_kl, 6),
                "top1_agreement_vs_fp16": round(top1_agree, 6),
                "total_predicted_tokens": n_pred,
                "compressed_chunks_only": {
                    "note": "Excludes cold-start Chunk 0 (which has zero prior cached KV tokens); scores chunks 1..N-1 only.",
                    "predicted_tokens": c_pred,
                    "ppl": round(comp_ppl, 6) if comp_ppl is not None else None,
                    "delta_ppl_vs_fp16": round(comp_delta_ppl, 6) if comp_delta_ppl is not None else None,
                    "rel_ppl_increase_pct": round(comp_rel_ppl_pct, 4) if comp_rel_ppl_pct is not None else None,
                    "mean_kl_vs_fp16": round(comp_kl, 6) if comp_kl is not None else None,
                    "top1_agreement_vs_fp16": round(comp_top1, 6) if comp_top1 is not None else None,
                },
                "wall_time_s": round(b["wall_time_s"], 4),
                "tokens_per_sec": round((total_tokens / b["wall_time_s"]) if b["wall_time_s"] > 0 else 0.0, 2),
                "end_of_window_storage_audit": last_window["storage_audit"],
                "end_of_window_live_tensor_audit": last_window["live_tensor_audit"],
                "window_audits": b["window_audits"],
            }

            if verbose:
                dp_str = f"{delta_ppl:+.4f}" if delta_ppl is not None else "n/a"
                bpw = last_window["storage_audit"]["effective_total_bpw"]
                print(
                    f"    [{track_name}] {method:<28s} PPL={ppl:8.4f} (dPPL={dp_str:>8s}) "
                    f"KL={mean_kl:7.4f} top1={top1_agree*100:5.1f}% bpw={bpw:.3f}"
                )

        tracks_output[track_name] = {
            "flush_policy": policy,
            "chunk_size": chunk_size,
            "methods": methods_out,
        }

    return {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "split": "test",
        "window_len": window_len,
        "num_windows": num_windows,
        "total_tokens": total_tokens,
        "total_predicted_tokens": num_windows * (window_len - 1),
        "chunk_size": chunk_size,
        "tracks": tracks_output,
    }


# ---------------------------------------------------------------------------
# Benchmark 2: Long-Context Exact Passkey / Needle-in-a-Haystack Retrieval
# ---------------------------------------------------------------------------


def _build_two_stage_passkey_ids(
    tokenizer: Any,
    haystack_corpus_ids: list[int],
    context_len: int,
    depth: float,
    sector: str,
    passkey: str,
    corpus_offset: int,
) -> tuple[list[int], list[int]]:
    """Assemble Two-Stage Document-Cache Serving inputs:
      - ``doc_ids``: EXACT length ``context_len`` (multiple of 64), containing ONLY
        the system header + natural English WikiText-2 haystack + embedded 6-digit passkey
        (NO question yet — zero possibility of question-guided FP16 answer leakage!).
      - ``query_ids``: short Question + assistant prompt fed ONLY AFTER 100.0% of
        ``doc_ids`` has been compressed to physical 2.500 bpw (6.40x vs FP16, 0 residual).
    """
    sentinel = "<<<HAYSTACK_NEEDLE_SLOT>>>"
    query_marker = "<<<QUESTION_STAGE_SPLIT>>>"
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
                f"Document:\n\n{sentinel}{query_marker}\n\n"
                f"Question: What is the exact six-digit secret authorization passkey for "
                f"vault sector {sector}? Reply with only the six-digit code."
            ),
        },
    ]
    templated = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    doc_part, query_str = templated.split(query_marker, maxsplit=1)
    header_str, doc_tail_str = doc_part.split(sentinel, maxsplit=1)

    needle_str = (
        f"\n\nThe secret authorization passkey for vault sector {sector} is {passkey}. "
        f"Remember this exact six-digit code.\n\n"
    )

    header_ids = tokenizer.encode(header_str, add_special_tokens=False)
    needle_ids = tokenizer.encode(needle_str, add_special_tokens=False)
    doc_tail_ids = tokenizer.encode(doc_tail_str, add_special_tokens=False)
    query_ids = tokenizer.encode(query_str, add_special_tokens=False)

    haystack_budget = context_len - len(header_ids) - len(needle_ids) - len(doc_tail_ids)
    if haystack_budget < 32:
        raise ValueError(
            f"context_len={context_len} too small for header ({len(header_ids)}) + "
            f"needle ({len(needle_ids)}) + doc_tail ({len(doc_tail_ids)})."
        )

    corpus_len = len(haystack_corpus_ids)
    start = corpus_offset % corpus_len
    if start + haystack_budget <= corpus_len:
        hay_slice = haystack_corpus_ids[start : start + haystack_budget]
    else:
        first_part = haystack_corpus_ids[start:]
        rem = haystack_budget - len(first_part)
        repeats = (rem // corpus_len) + 1
        hay_slice = first_part + (haystack_corpus_ids * repeats)[:rem]

    before_len = int(round(haystack_budget * depth))
    before_len = max(0, min(haystack_budget, before_len))
    doc_ids = (
        header_ids
        + hay_slice[:before_len]
        + needle_ids
        + hay_slice[before_len:haystack_budget]
        + doc_tail_ids
    )
    if len(doc_ids) != context_len:
        raise AssertionError(f"Constructed document length {len(doc_ids)} != requested {context_len}.")
    return doc_ids, query_ids


def eval_long_context_retrieval(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    context_lengths: Sequence[int] = (1024, 2048, 4096),
    depths: Sequence[float] = (0.10, 0.30, 0.50, 0.70, 0.90),
    methods: Sequence[str] = RETRIEVAL_METHODS,
    max_new_tokens: int = 20,
    flush_policy: FlushPolicy = "post_return_flush",
    seed: int = 20261229,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate exact 6-digit passkey retrieval under Two-Stage Document-Cache Serving.

    Protocol (exact KIVI ICML'24 Algorithm 1 serving semantics with ZERO question leakage):
      1. Stage 1 (Document Prefill): Prefill ONLY the document (exact ``L`` tokens, multiple
         of 64, NO question seen yet) and immediately compress 100.0% of the document KV-cache
         into physical ``2.500 bpw`` bytes (``6.40x`` vs FP16, ``0`` residual FP16 tokens).
         Audit ``audit_storage_bytes()`` and ``inspect_live_tensors()`` immediately after Stage 1.
      2. Stage 2 (Question & Greedy Decode): Feed the short question against the compressed
         ``2.500 bpw`` document KV-cache and decode greedily; every answer token must retrieve
         the passkey strictly from the compressed document cache.
    """
    for ctx_len in context_lengths:
        if ctx_len % 64 != 0:
            raise ValueError(f"Each retrieval context_len must be a multiple of 64, got {ctx_len}.")

    max_ctx = max(context_lengths)
    haystack_corpus_ids = load_wikitext2_tokens(
        tokenizer,
        min_tokens=max(16_384, max_ctx * 4),
        split="validation",
    )
    eos_ids = set(_extract_eos_token_ids(model, tokenizer))

    # Build all deterministic trial documents & queries up front so every method sees byte-identical inputs.
    rng = random.Random(seed)
    trials_spec: list[dict[str, Any]] = []
    used_passkeys: set[str] = set()
    trial_idx = 0
    for ctx_len in context_lengths:
        for depth in depths:
            while True:
                passkey = f"{rng.randint(100000, 999999)}"
                if passkey not in used_passkeys:
                    used_passkeys.add(passkey)
                    break
            sector = f"{chr(ord('A') + (trial_idx % 26))}-{10 + trial_idx}"
            doc_ids, query_ids = _build_two_stage_passkey_ids(
                tokenizer=tokenizer,
                haystack_corpus_ids=haystack_corpus_ids,
                context_len=int(ctx_len),
                depth=float(depth),
                sector=sector,
                passkey=passkey,
                corpus_offset=trial_idx * 733,
            )
            trials_spec.append(
                {
                    "trial_idx": trial_idx,
                    "context_len": int(ctx_len),
                    "query_len": len(query_ids),
                    "depth": float(depth),
                    "sector": sector,
                    "passkey": passkey,
                    "doc_ids": doc_ids,
                    "query_ids": query_ids,
                }
            )
            trial_idx += 1

    methods_out: dict[str, Any] = {}
    for method in methods:
        trial_results: list[dict[str, Any]] = []
        hits_by_len: dict[int, list[int]] = {int(c): [] for c in context_lengths}
        hits_by_depth: dict[str, list[int]] = {f"{d:.2f}": [] for d in depths}
        prefill_audits_by_len: dict[str, dict[str, Any]] = {}

        for spec in trials_spec:
            ctx_len = spec["context_len"]
            depth = spec["depth"]
            passkey = spec["passkey"]
            doc_tensor = torch.tensor([spec["doc_ids"]], dtype=torch.long, device=device)
            query_tensor = torch.tensor([spec["query_ids"]], dtype=torch.long, device=device)

            cache = PhysicalQuantizedKVCache(
                method=method,
                group_size=64,
                flush_policy=flush_policy,
            )

            # Stage 1: Prefill ONLY the document (no question yet) and compress 100% to 2.500 bpw.
            sync_device(device)
            t_pre0 = time.perf_counter()
            with torch.no_grad():
                _doc_out = model(input_ids=doc_tensor, cache=cache, use_cache=True)
            del _doc_out
            sync_device(device)
            prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

            # Audit physical storage IMMEDIATELY after Document Prefill (before Question arrives!).
            prefill_audit = cache.audit_storage_bytes()
            prefill_live = cache.inspect_live_tensors()
            if method != "fp16":
                if prefill_audit["residual_tokens_per_layer"] != 0:
                    raise AssertionError(
                        f"Post-document-prefill residual tokens != 0 for {method} at L={ctx_len}: "
                        f"{prefill_audit['residual_tokens_per_layer']}"
                    )
                if abs(prefill_audit["effective_total_bpw"] - 2.500) > 1e-6:
                    raise AssertionError(
                        f"Post-document-prefill effective_total_bpw != 2.500 for {method} at L={ctx_len}: "
                        f"{prefill_audit['effective_total_bpw']}"
                    )

            if str(ctx_len) not in prefill_audits_by_len:
                prefill_audits_by_len[str(ctx_len)] = {
                    "storage_audit": prefill_audit,
                    "live_tensor_audit": prefill_live,
                }

            # Stage 2: Feed Question strictly against the compressed Document KV-cache, then decode greedily.
            sync_device(device)
            t_dec0 = time.perf_counter()
            with torch.no_grad():
                q_out = model(input_ids=query_tensor, cache=cache, use_cache=True)
                next_tok = q_out.logits[:, -1:, :].argmax(dim=-1)
                del q_out

                generated_ids: list[int] = []
                for step in range(max_new_tokens):
                    tok_id = int(next_tok.item())
                    if tok_id in eos_ids:
                        break
                    generated_ids.append(tok_id)
                    if step + 1 >= max_new_tokens:
                        break
                    step_out = model(input_ids=next_tok, cache=cache, use_cache=True)
                    next_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
                    del step_out
            sync_device(device)
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0

            post_decode_audit = cache.audit_storage_bytes()
            post_decode_live = cache.inspect_live_tensors()
            del cache, doc_tensor, query_tensor, next_tok

            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            exact_match = passkey in generated_text
            hit = 1 if exact_match else 0
            hits_by_len[ctx_len].append(hit)
            hits_by_depth[f"{depth:.2f}"].append(hit)

            trial_results.append(
                {
                    "trial_idx": spec["trial_idx"],
                    "context_len": ctx_len,
                    "query_len": spec["query_len"],
                    "depth": depth,
                    "sector": spec["sector"],
                    "expected_passkey": passkey,
                    "generated_text": generated_text,
                    "generated_tokens": len(generated_ids),
                    "exact_match": exact_match,
                    "doc_prefill_ms": round(prefill_ms, 2),
                    "query_and_decode_ms": round(decode_ms, 2),
                    "post_doc_prefill_bpw": prefill_audit["effective_total_bpw"],
                    "post_doc_prefill_residual_tokens": prefill_audit["residual_tokens_per_layer"],
                    "post_decode_bpw": post_decode_audit["effective_total_bpw"],
                    "post_decode_residual_tokens": post_decode_audit["residual_tokens_per_layer"],
                    "post_decode_live_audit_passed": post_decode_live["passed"],
                }
            )

        total_hits = sum(1 for r in trial_results if r["exact_match"])
        total_trials = len(trial_results)
        overall_acc = (total_hits / total_trials) if total_trials > 0 else 0.0
        acc_by_len = {
            str(c): round(sum(vals) / len(vals), 4) if vals else 0.0
            for c, vals in hits_by_len.items()
        }
        acc_by_depth = {
            d_key: round(sum(vals) / len(vals), 4) if vals else 0.0
            for d_key, vals in hits_by_depth.items()
        }

        methods_out[method] = {
            "method": method,
            "flush_policy": flush_policy,
            "total_hits": total_hits,
            "total_trials": total_trials,
            "overall_accuracy": round(overall_acc, 4),
            "accuracy_by_context_len": acc_by_len,
            "accuracy_by_depth": acc_by_depth,
            "post_prefill_audits_by_context_len": prefill_audits_by_len,
            "trials": trial_results,
        }

        if verbose:
            by_len_str = " ".join(f"L={k}:{v*100:5.1f}%" for k, v in acc_by_len.items())
            print(
                f"  [Retrieval] {method:<26s} overall={overall_acc*100:5.1f}% "
                f"({total_hits:2d}/{total_trials:2d}) | {by_len_str}"
            )

        empty_device_cache(device)

    return {
        "haystack_source": "Salesforce/wikitext (wikitext-2-raw-v1, validation split)",
        "context_lengths": [int(c) for c in context_lengths],
        "depths": [float(d) for d in depths],
        "trials_per_method": len(trials_spec),
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "methods": methods_out,
    }


# ---------------------------------------------------------------------------
# Benchmark 3: Side-by-Side Deterministic Generation
# ---------------------------------------------------------------------------


SIDE_BY_SIDE_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "id": "technical_kv_quantization",
        "category": "technical_explanation",
        "system": (
            "You are a concise computer systems engineer writing clear, technically accurate explanations."
        ),
        "user": (
            "Context: During autoregressive decoding in decoder-only transformers, every attention layer "
            "stores past Key and Value tensors of shape [batch, num_kv_heads, seq_len, head_dim] in memory. "
            "At long context lengths and high concurrency, reading these FP16 KV-cache tensors from memory "
            "becomes the dominant latency and capacity bottleneck. Post-RoPE Key tensors also exhibit "
            "persistent channel-wise mean offsets and heavy-tailed coordinate outliers.\n\n"
            "Task: In 3 to 4 crisp sentences, explain why 2-bit KV-cache quantization hurts accuracy when "
            "applied naively per token, and how centering plus orthogonal mixing before 4D vector "
            "quantization mitigates outlier distortion at 2.5 bits per weight."
        ),
    },
    {
        "id": "multistep_arithmetic_reasoning",
        "category": "multistep_reasoning",
        "system": (
            "You are a careful mathematical problem solver. Show each arithmetic step briefly and state "
            "the exact final numerical answer clearly."
        ),
        "user": (
            "A regional distribution warehouse packs medical supply kits across three shifts on Monday:\n"
            "- Morning shift runs for 8 hours and assembles 45 kits per hour, but 14 kits fail quality inspection.\n"
            "- Afternoon shift runs for 6 hours and assembles 52 kits per hour, with 9 kits failing inspection.\n"
            "- Night shift runs for 4 hours and assembles 38 kits per hour, with 5 kits failing inspection.\n\n"
            "All passing kits from the three shifts are combined and packed into shipping crates that hold "
            "exactly 24 kits each. How many full crates are packed, and how many leftover passing kits remain?"
        ),
    },
    {
        "id": "reading_comprehension_extraction",
        "category": "reading_comprehension",
        "system": (
            "You are a factual research assistant. Answer using only facts explicitly stated in the passage."
        ),
        "user": (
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
    },
)


def eval_side_by_side_generation(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    methods: Sequence[str] = GENERATION_METHODS,
    prompts: Sequence[dict[str, str]] = SIDE_BY_SIDE_PROMPTS,
    max_new_tokens: int = 192,
    flush_policy: FlushPolicy = "post_return_flush",
    verbose: bool = True,
) -> dict[str, Any]:
    """Run deterministic greedy ``model.generate(..., cache=cache)`` across all methods side-by-side.

    Uses identical ``post_return_flush`` (group_size=64, KIVI ICML'24 Algorithm 1 streaming)
    across ALL compressed methods so per-token and dual-axis methods share identical compressed
    block size (2.500 bpw) and residual flushing rules. Note that on short prompts (~165-248
    tokens), Token 0 is predicted during the FP16 prefill pass and the trailing (<64) residual
    buffer raises total effective_total_bpw above 2.500 bpw (asymptotically converging to
    2.500 bpw at long context, as audited in Suite 2).
    """
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        model.generation_config.repetition_penalty = 1.0
    greedy_cfg = _build_greedy_generation_config(model, tokenizer, max_new_tokens=max_new_tokens)

    prompt_records: list[dict[str, Any]] = []
    for p in prompts:
        messages = [
            {"role": "system", "content": p["system"]},
            {"role": "user", "content": p["user"]},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        prompt_len = int(input_ids.shape[1])

        outputs_by_method: dict[str, Any] = {}
        ref_gen_ids: list[int] | None = None
        ref_gen_text: str | None = None

        # Ensure fp16 runs first if present so reference metrics are always computed cleanly.
        ordered_methods = (
            ["fp16"] + [m for m in methods if m != "fp16"]
            if "fp16" in methods
            else list(methods)
        )

        for method in ordered_methods:
            cache = PhysicalQuantizedKVCache(
                method=method,
                group_size=64,
                flush_policy=flush_policy,
            )
            sync_device(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                seq_out = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    cache=cache,
                    generation_config=greedy_cfg,
                )
            sync_device(device)
            elapsed_s = time.perf_counter() - t0

            gen_ids = [int(t) for t in seq_out[0, prompt_len:].tolist()]
            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

            storage_audit = cache.audit_storage_bytes()
            live_audit = cache.inspect_live_tensors()
            del cache, seq_out

            if method == "fp16":
                ref_gen_ids = gen_ids
                ref_gen_text = gen_text

            first_div = (
                compute_first_divergence(ref_gen_ids, gen_ids)
                if ref_gen_ids is not None
                else None
            )
            tok_em_pct = (
                compute_token_exact_match_pct(ref_gen_ids, gen_ids)
                if ref_gen_ids is not None
                else None
            )
            prefix_match = (
                len(gen_ids) if first_div is None else first_div
            ) if ref_gen_ids is not None else None
            rouge_l = (
                compute_rouge_l_f1(ref_gen_text, gen_text)
                if ref_gen_text is not None
                else None
            )

            outputs_by_method[method] = {
                "method": method,
                "flush_policy": flush_policy,
                "prompt_tokens": prompt_len,
                "generated_tokens": len(gen_ids),
                "generated_ids": gen_ids,
                "generated_text": gen_text,
                "first_divergence_token_idx": first_div,
                "prefix_exact_match_tokens": prefix_match,
                "token_exact_match_pct": tok_em_pct,
                "rouge_l_f1_vs_fp16": rouge_l,
                "wall_time_s": round(elapsed_s, 4),
                "storage_audit": storage_audit,
                "live_tensor_audit": live_audit,
            }

            if verbose:
                div_str = "exact" if first_div is None else f"tok@{first_div}"
                print(
                    f"  [Gen:{p['id']}] {method:<24s} ROUGE-L={rouge_l if rouge_l is not None else 0:.4f} "
                    f"tokEM={tok_em_pct if tok_em_pct is not None else 0:5.1f}% div={div_str:<7s} "
                    f"comp_bpw={storage_audit['compressed_bpw']:.3f} eff_bpw={storage_audit['effective_total_bpw']:.3f} "
                    f"res_tok={storage_audit['residual_tokens_per_layer']}"
                )

        # Preserve caller method ordering in output dictionary
        ordered_out = {m: outputs_by_method[m] for m in methods}
        prompt_records.append(
            {
                "prompt_id": p["id"],
                "category": p["category"],
                "system": p["system"],
                "user": p["user"],
                "prompt_tokens": prompt_len,
                "methods": ordered_out,
            }
        )
        del input_ids, attention_mask
        empty_device_cache(device)

    # Aggregate summary per method across prompts
    summary_by_method: dict[str, Any] = {}
    for method in methods:
        rouges = [
            rec["methods"][method]["rouge_l_f1_vs_fp16"]
            for rec in prompt_records
            if rec["methods"][method]["rouge_l_f1_vs_fp16"] is not None
        ]
        ems = [
            rec["methods"][method]["token_exact_match_pct"]
            for rec in prompt_records
            if rec["methods"][method]["token_exact_match_pct"] is not None
        ]
        prefixes = [
            rec["methods"][method]["prefix_exact_match_tokens"]
            for rec in prompt_records
            if rec["methods"][method]["prefix_exact_match_tokens"] is not None
        ]
        summary_by_method[method] = {
            "mean_rouge_l_f1_vs_fp16": round(float(np.mean(rouges)), 6) if rouges else None,
            "mean_token_exact_match_pct": round(float(np.mean(ems)), 4) if ems else None,
            "mean_prefix_exact_match_tokens": round(float(np.mean(prefixes)), 2) if prefixes else None,
        }

    return {
        "max_new_tokens": max_new_tokens,
        "flush_policy": flush_policy,
        "decoding": "greedy (do_sample=False, repetition_penalty=1.0)",
        "methodology_disclosure": {
            "token_0_from_fp16_prefill": flush_policy == "post_return_flush",
            "compressed_block_bpw": 2.500,
            "note": (
                "Follows KIVI ICML'24 Algorithm 1 streaming semantics (post_return_flush, group_size=64). "
                "On short prompts (~165-248 tokens), the trailing <64-token FP16 residual tail raises "
                "end-of-generation effective_total_bpw above 2.500 bpw (~3.0-4.9 bpw; varies if a collapsing "
                "baseline emits early EOS); exact 2.500 bpw (6.40x) compressed KV storage is audited per-chunk "
                "here and at 100.0% document coverage (0 residual) in Suite 2."
            ),
        },
        "num_prompts": len(prompt_records),
        "summary_by_method": summary_by_method,
        "prompts": prompt_records,
    }


# ---------------------------------------------------------------------------
# Multi-Suite & Scaling-Curve Orchestrator
# ---------------------------------------------------------------------------


def _safe_model_slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id).strip("_")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def run_model_benchmark_suite(
    model_id: str,
    device: torch.device,
    suites: Sequence[str] = ("wikitext2", "retrieval", "generation"),
    wikitext_window_len: int = 1024,
    wikitext_num_windows: int = 4,
    wikitext_chunk_size: int = 64,
    retrieval_context_lengths: Sequence[int] = (1024, 2048, 4096),
    retrieval_depths: Sequence[float] = (0.10, 0.30, 0.50, 0.70, 0.90),
    retrieval_max_new_tokens: int = 20,
    generation_max_new_tokens: int = 192,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all requested benchmark suites on a single model and release memory cleanly."""
    if verbose:
        print(f"\n{'=' * 78}\nLoading model: {model_id} on {device}\n{'=' * 78}")

    t_start = time.perf_counter()
    model, tokenizer = load_model_and_tokenizer(model_id, device=device)

    cfg = model.config
    model_info = {
        "model_id": model_id,
        "num_hidden_layers": int(getattr(cfg, "num_hidden_layers", 0)),
        "num_attention_heads": int(getattr(cfg, "num_attention_heads", 0)),
        "num_key_value_heads": int(getattr(cfg, "num_key_value_heads", 0)),
        "hidden_size": int(getattr(cfg, "hidden_size", 0)),
        "head_dim": int(
            getattr(cfg, "head_dim", getattr(cfg, "hidden_size", 0) // max(1, getattr(cfg, "num_attention_heads", 1)))
        ),
        "vocab_size": int(getattr(cfg, "vocab_size", 0)),
        "dtype": str(next(model.parameters()).dtype),
    }

    report: dict[str, Any] = {
        "model_info": model_info,
        "suites": {},
    }

    try:
        if "wikitext2" in suites:
            if verbose:
                print(f"\n--- Suite 1: WikiText-2 Perplexity ({wikitext_num_windows}x{wikitext_window_len}) ---")
            report["suites"]["wikitext2_perplexity"] = eval_wikitext2_perplexity(
                model=model,
                tokenizer=tokenizer,
                device=device,
                window_len=wikitext_window_len,
                num_windows=wikitext_num_windows,
                chunk_size=wikitext_chunk_size,
                verbose=verbose,
            )

        if "retrieval" in suites:
            if verbose:
                print(
                    f"\n--- Suite 2: Long-Context Exact Retrieval "
                    f"(lengths={list(retrieval_context_lengths)}, depths={list(retrieval_depths)}) ---"
                )
            report["suites"]["long_context_retrieval"] = eval_long_context_retrieval(
                model=model,
                tokenizer=tokenizer,
                device=device,
                context_lengths=retrieval_context_lengths,
                depths=retrieval_depths,
                max_new_tokens=retrieval_max_new_tokens,
                verbose=verbose,
            )

        if "generation" in suites:
            if verbose:
                print(f"\n--- Suite 3: Side-by-Side Deterministic Generation (max_new_tokens={generation_max_new_tokens}) ---")
            report["suites"]["side_by_side_generation"] = eval_side_by_side_generation(
                model=model,
                tokenizer=tokenizer,
                device=device,
                max_new_tokens=generation_max_new_tokens,
                verbose=verbose,
            )
    finally:
        del model, tokenizer
        empty_device_cache(device)

    report["total_model_wall_time_s"] = round(time.perf_counter() - t_start, 2)
    return report


def run_scaling_benchmark(
    models: Sequence[str] = DEFAULT_MODELS,
    out_path: Path | str = Path("results/benchmark_results_audited.json"),
    checkpoint_dir: Path | str | None = None,
    device: str | torch.device | None = None,
    suites: Sequence[str] = ("wikitext2", "retrieval", "generation"),
    wikitext_window_len: int = 1024,
    wikitext_num_windows: int = 4,
    wikitext_chunk_size: int = 64,
    retrieval_context_lengths: Sequence[int] = (1024, 2048, 4096),
    retrieval_depths: Sequence[float] = (0.10, 0.30, 0.50, 0.70, 0.90),
    retrieval_max_new_tokens: int = 20,
    generation_max_new_tokens: int = 192,
    repo_root: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run scaling-curve benchmarks across multiple Qwen2.5 models with atomic checkpoints."""
    dev = resolve_device(device)
    out_file = Path(out_path)
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else out_file.parent / "checkpoints"

    consolidated: dict[str, Any] = {
        "schema_version": "1.0.0",
        "environment": collect_environment_metadata(dev, repo_root=repo_root),
        "config": {
            "models": list(models),
            "suites": list(suites),
            "wikitext_window_len": wikitext_window_len,
            "wikitext_num_windows": wikitext_num_windows,
            "wikitext_chunk_size": wikitext_chunk_size,
            "retrieval_context_lengths": [int(c) for c in retrieval_context_lengths],
            "retrieval_depths": [float(d) for d in retrieval_depths],
            "retrieval_max_new_tokens": retrieval_max_new_tokens,
            "generation_max_new_tokens": generation_max_new_tokens,
        },
        "models": {},
    }

    t_all = time.perf_counter()
    for model_id in models:
        model_report = run_model_benchmark_suite(
            model_id=model_id,
            device=dev,
            suites=suites,
            wikitext_window_len=wikitext_window_len,
            wikitext_num_windows=wikitext_num_windows,
            wikitext_chunk_size=wikitext_chunk_size,
            retrieval_context_lengths=retrieval_context_lengths,
            retrieval_depths=retrieval_depths,
            retrieval_max_new_tokens=retrieval_max_new_tokens,
            generation_max_new_tokens=generation_max_new_tokens,
            verbose=verbose,
        )
        consolidated["models"][model_id] = model_report

        # Save per-model checkpoint AND refresh consolidated output atomically.
        ckpt_path = ckpt_dir / f"{_safe_model_slug(model_id)}.json"
        _write_json_atomic(
            ckpt_path,
            {
                "schema_version": consolidated["schema_version"],
                "environment": consolidated["environment"],
                "model_id": model_id,
                "report": model_report,
            },
        )
        consolidated["total_wall_time_s"] = round(time.perf_counter() - t_all, 2)
        _write_json_atomic(out_file, consolidated)

        if verbose:
            print(f"  [Checkpoint] Saved {ckpt_path} and updated {out_file}")

        empty_device_cache(dev)

    return consolidated


__all__ = [
    "DEFAULT_MODELS",
    "TRACK_A_METHODS",
    "TRACK_B_METHODS",
    "RETRIEVAL_METHODS",
    "GENERATION_METHODS",
    "SIDE_BY_SIDE_PROMPTS",
    "resolve_device",
    "sync_device",
    "empty_device_cache",
    "collect_environment_metadata",
    "load_model_and_tokenizer",
    "load_wikitext2_tokens",
    "compute_first_divergence",
    "compute_token_exact_match_pct",
    "compute_rouge_l_f1",
    "eval_wikitext2_perplexity",
    "eval_long_context_retrieval",
    "eval_side_by_side_generation",
    "run_model_benchmark_suite",
    "run_scaling_benchmark",
]
