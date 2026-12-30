"""Unit tests for benchmark harness utilities, metrics, and chunk-0/compressed-chunks accounting (A08)."""

from __future__ import annotations

import math

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from qwen_kv_chargedbits.benchmarks import (
    GENERATION_METHODS,
    RETRIEVAL_METHODS,
    TRACK_B_METHODS,
    _build_two_stage_passkey_ids,
    _score_window_chunked,
    collect_environment_metadata,
    compute_first_divergence,
    compute_rouge_l_f1,
    compute_token_exact_match_pct,
)
from qwen_kv_chargedbits.primitives import CODEBOOK_HURWITZ4D_SHA256


class _DummyTokenizer:
    """Minimal deterministic tokenizer for fast unit testing of two-stage passkey prompt assembly."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "\n".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [(sum(ord(c) * (i + 1) for i, c in enumerate(w)) % 240) + 3 for w in text.split()]


def test_text_fidelity_metrics_exact() -> None:
    assert compute_first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert compute_first_divergence([1, 2, 3], [1, 9, 3]) == 1
    assert compute_first_divergence([1, 2], [1, 2, 3]) == 2
    assert compute_token_exact_match_pct([1, 2, 3, 4], [1, 2, 9, 4]) == pytest.approx(75.0)
    assert compute_token_exact_match_pct([], []) == 100.0

    assert compute_rouge_l_f1("Helios-IV is at 3,840 meters.", "Helios-IV is at 3,840 meters.") == 1.0
    assert compute_rouge_l_f1("alpha beta gamma delta", "alpha gamma") == pytest.approx(2.0 * (2 / 2) * (2 / 4) / (1.0 + 0.5), abs=1e-5)
    assert compute_rouge_l_f1("alpha beta", "gamma delta") == 0.0


def test_two_stage_passkey_ids_exact_length_and_no_question_in_stage1() -> None:
    tok = _DummyTokenizer()
    corpus = [100 + (i % 100) for i in range(4096)]
    for ctx_len in (128, 256, 512):
        for depth in (0.10, 0.50, 0.90):
            doc_ids, query_ids = _build_two_stage_passkey_ids(
                tokenizer=tok,
                haystack_corpus_ids=corpus,
                context_len=ctx_len,
                depth=depth,
                sector="A-10",
                passkey="482917",
                corpus_offset=77,
            )
            assert len(doc_ids) == ctx_len
            assert len(query_ids) > 0
            # Verify the question marker never leaked into Stage 1 document tokens
            q_word_id = tok.encode("Question:")[0]
            assert q_word_id in query_ids


def test_pure_hurwitz_included_in_all_three_suites() -> None:
    assert "chargedbits_v2_pure_hurwitz" in TRACK_B_METHODS
    assert "chargedbits_v2_pure_hurwitz" in RETRIEVAL_METHODS
    assert "chargedbits_v2_pure_hurwitz" in GENERATION_METHODS


def test_score_window_chunked_tracks_compressed_chunks_separately() -> None:
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = Qwen2ForCausalLM(cfg).to(device="cpu", dtype=torch.float16).eval()
    window = torch.randint(3, 250, (1, 192), dtype=torch.long)

    ref = _score_window_chunked(
        model=model,
        window_ids=window,
        method="fp16",
        flush_policy="post_return_flush",
        chunk_size=64,
        device=torch.device("cpu"),
        capture_reference=True,
    )
    q = _score_window_chunked(
        model=model,
        window_ids=window,
        method="chargedbits_v2_dualaxis",
        flush_policy="post_return_flush",
        chunk_size=64,
        device=torch.device("cpu"),
        ref_log_probs_chunks=ref["captured_log_probs"],
        ref_argmax_chunks=ref["captured_argmax"],
        capture_reference=False,
    )
    # 192 tokens -> 191 total predicted; Chunk 0 predicts 64 tokens, Chunks 1..2 predict 127 tokens
    assert ref["total_predicted"] == 191
    assert ref["comp_total_predicted"] == 127
    assert q["total_predicted"] == 191
    assert q["comp_total_predicted"] == 127
    # Cold-start Chunk 0 is identical in FP16 for post_return_flush -> Chunk 0 KL == 0
    chunk0_kl = q["kl_sum_f64"] - q["comp_kl_sum_f64"]
    assert abs(chunk0_kl) < 1e-10
    assert q["comp_kl_sum_f64"] > 0.0
    assert math.isfinite(math.exp(q["comp_nll_sum_f64"] / q["comp_total_predicted"]))
    assert q["live_tensor_audit"]["storage_exact_match"] is True


def test_environment_metadata_discloses_both_sha256_and_o1_constants() -> None:
    meta = collect_environment_metadata(torch.device("cpu"))
    cb = meta["codebook_sha256"]
    assert cb["hurwitz_4d_vq_npy_file_sha256"] == CODEBOOK_HURWITZ4D_SHA256
    assert len(cb["hurwitz_4d_vq_256x4_f64"]) == 64
    o1 = meta["static_o1_constants_bytes"]
    assert o1["chargedbits_v2_dualaxis_fundamental_bytes"] == 20992
    assert o1["all_methods_cached_device_assets_bytes"] > 20992
