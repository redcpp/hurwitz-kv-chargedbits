"""Formal verification of PhysicalQuantizedKVCache storage auditing, counterfactual
future-perturbation causality, and end-to-end HuggingFace `generate()` compatibility.

Proves:
  1. Live Object-Graph Zero-Hidden-Tensor Audit:
     - ZERO float32/float64/bfloat16 tensors stored anywhere in the cache object graph.
     - ZERO uncompressed historical float16 tensors outside `meta_fp16` (and bounded
       `k_residual`/`v_residual` when non-empty).
     - `inspect_live_tensors()["total_walked_bytes"] == audit_storage_bytes()["total_stored_bytes"]`
       AND matches an independent recursive Python object-graph walker.
     - After exact multiple-of-64 prefill: `residual_fp16_bytes == 0` and
       `effective_total_bpw == 2.500` (exact to 1e-12).
     - Negative control: injecting a hidden tensor is caught immediately by `inspect_live_tensors()`.
  2. Counterfactual Future-Perturbation Causality Proof:
     - Tiny deterministic `Qwen2ForCausalLM` (2 layers, H=2, KV_H=2, D=64) streamed in
       chunks of 64 (total L=192) under `post_return_flush`.
     - Perturbing future chunk `[128..191]` OR perturbing intra-chunk token `t=100`
       inside chunk 1 `[64..127]` yields BIT-FOR-BIT IDENTICAL (`torch.equal`) logits
       at ALL positions `t < 100` for EVERY method.
     - Negative control proves intra-chunk perturbation DOES leak if per-channel
       quantization is applied prematurely before scoring (`flush_policy="immediate"`).
  3. End-to-End HuggingFace `generate()` Compatibility:
     - Runs `model.generate(..., past_key_values=cache, max_new_tokens=8, do_sample=False)`
       across ALL methods on CPU and Apple MPS (when available), verifying exact
       `get_seq_length()`, deterministic outputs, and audited physical byte counts.
"""

from __future__ import annotations

import dataclasses
import functools
import types
from typing import Any

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import Cache

from qwen_kv_chargedbits.kv_cache import PhysicalQuantizedCacheLayer, PhysicalQuantizedKVCache
from qwen_kv_chargedbits.quantizers import get_kv_axes

COMPRESSED_METHODS: tuple[str, ...] = (
    "group_int2",
    "group_nf2",
    "kivi_2bit",
    "hadamard_1d_nf2_dualaxis",
    "chargedbits_v0",
    "chargedbits_v2_pertoken",
    "chargedbits_v2_dualaxis",
    "chargedbits_v2_pure_hurwitz",
)

ALL_METHODS: tuple[str, ...] = ("fp16",) + COMPRESSED_METHODS

PER_TOKEN_COMPRESSED_METHODS: tuple[str, ...] = (
    "group_int2",
    "group_nf2",
    "chargedbits_v0",
    "chargedbits_v2_pertoken",
)

PER_CHANNEL_K_METHODS: tuple[str, ...] = (
    "kivi_2bit",
    "hadamard_1d_nf2_dualaxis",
    "chargedbits_v2_dualaxis",
    "chargedbits_v2_pure_hurwitz",
)


# ---------------------------------------------------------------------------
# Independent live object-graph walker & tiny deterministic Qwen2 builder
# ---------------------------------------------------------------------------


def _independent_walk_live_tensors(root: Any) -> list[dict[str, Any]]:
    """Independently traverse the full Python object graph of `root` to find every live torch.Tensor."""
    visited: set[int] = set()
    seen_tensors: set[int] = set()
    found: list[dict[str, Any]] = []

    skip_types = (
        type,
        types.ModuleType,
        types.FunctionType,
        types.BuiltinFunctionType,
        types.MethodType,
        torch.dtype,
        torch.device,
        int,
        float,
        str,
        bytes,
        bytearray,
        bool,
        type(None),
    )

    def _walk(obj: Any, path: str, field_name: str) -> None:
        if isinstance(obj, torch.Tensor):
            tid = id(obj)
            if tid in seen_tensors:
                return
            seen_tensors.add(tid)
            found.append(
                {
                    "path": path,
                    "field": field_name,
                    "dtype": obj.dtype,
                    "shape": tuple(obj.shape),
                    "bytes": int(obj.numel() * obj.element_size()),
                }
            )
            return

        if isinstance(obj, skip_types):
            return

        oid = id(obj)
        if oid in visited:
            return
        visited.add(oid)

        if isinstance(obj, (list, tuple, set, frozenset)):
            for i, item in enumerate(obj):
                _walk(item, f"{path}[{i}]", field_name)
            return

        if isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, f"{path}[{k!r}]", str(k))
            return

        if isinstance(obj, functools.partial):
            _walk(obj.args, f"{path}.args", f"{field_name}.args")
            _walk(obj.keywords, f"{path}.keywords", f"{field_name}.keywords")
            return

        seen_attrs: set[str] = set()
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            for f in dataclasses.fields(obj):
                seen_attrs.add(f.name)
                _walk(getattr(obj, f.name), f"{path}.{f.name}", f.name)

        obj_dict = getattr(obj, "__dict__", None)
        if isinstance(obj_dict, dict):
            for k, v in obj_dict.items():
                if k not in seen_attrs:
                    seen_attrs.add(k)
                    _walk(v, f"{path}.{k}", str(k))

        for cls in type(obj).__mro__:
            slots = getattr(cls, "__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for slot in slots:
                if slot in ("__dict__", "__weakref__") or slot in seen_attrs:
                    continue
                if hasattr(obj, slot):
                    seen_attrs.add(slot)
                    _walk(getattr(obj, slot), f"{path}.{slot}", str(slot))

    _walk(root, "cache", "root")
    return found


def _build_tiny_qwen2(device: str = "cpu", dtype: torch.dtype = torch.float16) -> Qwen2ForCausalLM:
    """Build a fast, deterministic 2-layer Qwen2ForCausalLM (head_dim=64, runs in <0.5s)."""
    torch.manual_seed(20261229)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=512,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype)
    model.eval()
    return model


def _stream_chunks_logits(
    model: Qwen2ForCausalLM,
    input_ids: torch.Tensor,
    cache: PhysicalQuantizedKVCache,
    chunk_size: int = 64,
) -> torch.Tensor:
    logits_parts: list[torch.Tensor] = []
    seq_len = int(input_ids.shape[1])
    with torch.no_grad():
        for start in range(0, seq_len, chunk_size):
            chunk = input_ids[:, start : start + chunk_size]
            out = model(chunk, cache=cache, use_cache=True)
            logits_parts.append(out.logits)
    return torch.cat(logits_parts, dim=1)


# ---------------------------------------------------------------------------
# 1. Live Object-Graph Zero-Hidden-Tensor Audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", COMPRESSED_METHODS)
def test_live_object_graph_zero_hidden_tensors_exact_multiple_of_64_prefill(method: str) -> None:
    cache = PhysicalQuantizedKVCache(
        method=method,
        group_size=64,
        flush_policy="prefill_compress_decode_stream",
    )
    assert isinstance(cache, Cache)

    gen = torch.Generator(device="cpu").manual_seed(20261229)
    num_layers = 2
    b, h, chunk_l, d = 1, 2, 64, 64
    num_chunks = 2
    total_l = chunk_l * num_chunks

    for _ in range(num_chunks):
        for layer_idx in range(num_layers):
            k = torch.randn((b, h, chunk_l, d), generator=gen, dtype=torch.float16)
            v = torch.randn((b, h, chunk_l, d), generator=gen, dtype=torch.float16)
            full_k, full_v = cache.update(k, v, layer_idx=layer_idx)
            assert full_k.dtype == torch.float16
            assert full_v.dtype == torch.float16

    assert cache.get_seq_length() == total_l
    audit = cache.audit_storage_bytes()
    live = cache.inspect_live_tensors()

    # Exact byte agreement between live object-graph audit and storage accounting
    assert live["passed"] is True
    assert live["bytes_match_audit"] is True
    assert live["forbidden_tensors"] == []
    assert live["total_walked_bytes"] == audit["total_stored_bytes"]

    # After exact multiple-of-64 prefill: ZERO residual FP16 bytes, exact 2.500 bpw (6.40x)
    assert audit["residual_fp16_bytes"] == 0
    assert audit["effective_total_bpw"] == pytest.approx(2.500, abs=1e-12)
    assert audit["compressed_bpw"] == pytest.approx(2.500, abs=1e-12)
    assert audit["compression_ratio_vs_fp16"] == pytest.approx(6.40, abs=1e-12)

    expected_bytes = num_layers * 2 * ((b * h * total_l * d * 20) // 64)
    assert audit["total_stored_bytes"] == expected_bytes

    # Independent object-graph walk proves zero hidden tensors of any forbidden dtype/field
    walked = _independent_walk_live_tensors(cache)
    assert sum(t["bytes"] for t in walked) == audit["total_stored_bytes"]
    for t in walked:
        assert t["dtype"] not in (torch.float32, torch.float64, torch.bfloat16), (
            f"Forbidden high-precision tensor found in cache: {t}"
        )
        if t["dtype"] == torch.float16:
            assert t["field"] == "meta_fp16", (
                f"Uncompressed historical FP16 tensor leaked outside meta_fp16: {t}"
            )
        else:
            assert t["dtype"] == torch.uint8 and t["field"] == "codes_u8", (
                f"Unexpected tensor in compressed cache: {t}"
            )

    # Verify layers deliberately do not attach uncompressed `.keys` / `.values` attributes
    for layer in cache.layers:
        assert isinstance(layer, PhysicalQuantizedCacheLayer)
        assert not hasattr(layer, "keys")
        assert not hasattr(layer, "values")


@pytest.mark.parametrize("method", COMPRESSED_METHODS)
def test_live_object_graph_audit_decode_residual_lifecycle(method: str) -> None:
    """Verify exact accounting during partial decode residual (L=64+5) and automatic
    flush back to 0 residual bytes / 2.500 bpw upon completing the 64-token block (L=128).
    """
    cache = PhysicalQuantizedKVCache(
        method=method,
        group_size=64,
        flush_policy="prefill_compress_decode_stream",
    )
    gen = torch.Generator(device="cpu").manual_seed(77)
    num_layers = 2
    b, h, d = 1, 2, 64

    # 1. Exact 64-token prefill
    for layer_idx in range(num_layers):
        k = torch.randn((b, h, 64, d), generator=gen, dtype=torch.float16)
        v = torch.randn((b, h, 64, d), generator=gen, dtype=torch.float16)
        cache.update(k, v, layer_idx=layer_idx)

    # 2. Five single-token decode steps (L = 69)
    for _ in range(5):
        for layer_idx in range(num_layers):
            k1 = torch.randn((b, h, 1, d), generator=gen, dtype=torch.float16)
            v1 = torch.randn((b, h, 1, d), generator=gen, dtype=torch.float16)
            cache.update(k1, v1, layer_idx=layer_idx)

    assert cache.get_seq_length() == 69
    audit_mid = cache.audit_storage_bytes()
    live_mid = cache.inspect_live_tensors()
    walked_mid = _independent_walk_live_tensors(cache)

    assert live_mid["total_walked_bytes"] == audit_mid["total_stored_bytes"]
    assert sum(t["bytes"] for t in walked_mid) == audit_mid["total_stored_bytes"]
    for t in walked_mid:
        assert t["dtype"] not in (torch.float32, torch.float64, torch.bfloat16)
        if t["dtype"] == torch.float16:
            assert t["field"] in {"meta_fp16", "k_residual", "v_residual"}

    k_axis, v_axis = get_kv_axes(method)
    if k_axis == "per_token" and v_axis == "per_token":
        assert audit_mid["residual_fp16_bytes"] == 0
        assert audit_mid["effective_total_bpw"] == pytest.approx(2.500, abs=1e-12)
    else:
        expected_res_bytes = num_layers * 2 * (b * h * 5 * d * 2)
        assert audit_mid["residual_fp16_bytes"] == expected_res_bytes
        assert audit_mid["compressed_bpw"] == pytest.approx(2.500, abs=1e-12)
        assert audit_mid["effective_total_bpw"] > 2.500

    # 3. Remaining 59 single-token decode steps (total L = 128 -> exact multiple of 64)
    for _ in range(59):
        for layer_idx in range(num_layers):
            k1 = torch.randn((b, h, 1, d), generator=gen, dtype=torch.float16)
            v1 = torch.randn((b, h, 1, d), generator=gen, dtype=torch.float16)
            cache.update(k1, v1, layer_idx=layer_idx)

    assert cache.get_seq_length() == 128
    audit_end = cache.audit_storage_bytes()
    live_end = cache.inspect_live_tensors()
    assert live_end["total_walked_bytes"] == audit_end["total_stored_bytes"]
    assert audit_end["residual_fp16_bytes"] == 0
    assert audit_end["effective_total_bpw"] == pytest.approx(2.500, abs=1e-12)


def test_live_object_graph_audit_negative_control_catches_hidden_tensors() -> None:
    """Prove `inspect_live_tensors()` actually rejects hidden FP32/FP16 tensors."""
    cache = PhysicalQuantizedKVCache(
        method="chargedbits_v2_dualaxis",
        group_size=64,
        flush_policy="prefill_compress_decode_stream",
    )
    k = torch.randn((1, 2, 64, 64), dtype=torch.float16)
    v = torch.randn((1, 2, 64, 64), dtype=torch.float16)
    cache.update(k, v, layer_idx=0)
    assert cache.inspect_live_tensors()["passed"] is True

    # Inject a hidden float32 tensor into layer 0 -> MUST fail audit
    cache.layers[0]._secret_fp32_buffer = torch.zeros((4, 4), dtype=torch.float32)
    with pytest.raises(AssertionError):
        cache.inspect_live_tensors()
    del cache.layers[0]._secret_fp32_buffer

    # Inject a hidden uncompressed float16 tensor into layer 0 -> MUST fail audit
    cache.layers[0]._secret_fp16_history = torch.zeros((1, 2, 64, 64), dtype=torch.float16)
    with pytest.raises(AssertionError):
        cache.inspect_live_tensors()
    del cache.layers[0]._secret_fp16_history

    # After cleanup, audit passes cleanly again
    assert cache.inspect_live_tensors()["passed"] is True


def test_live_object_graph_audit_fp16_baseline() -> None:
    cache = PhysicalQuantizedKVCache(method="fp16", group_size=64)
    k = torch.randn((1, 2, 64, 64), dtype=torch.float16)
    v = torch.randn((1, 2, 64, 64), dtype=torch.float16)
    cache.update(k, v, layer_idx=0)
    audit = cache.audit_storage_bytes()
    live = cache.inspect_live_tensors()
    assert live["total_walked_bytes"] == audit["total_stored_bytes"]
    assert audit["effective_total_bpw"] == pytest.approx(16.0, abs=1e-12)
    assert audit["compression_ratio_vs_fp16"] == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Counterfactual Future-Perturbation Causality Proof
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ALL_METHODS)
def test_counterfactual_future_perturbation_causality_post_return_flush(method: str) -> None:
    """Mathematically prove ZERO future causal leakage under `post_return_flush` (chunk=64, L=192):
      - Sequence A = [tok_0..127, future_A_128..191]
      - Sequence B = [tok_0..127, future_B_128..191] (future_B != future_A)
      - Sequence C = A with token t=100 perturbed INSIDE chunk 1 [64..127]
    Logits at ALL positions t < 128 (A vs B) and ALL positions t < 100 (A vs C) MUST be
    BIT-FOR-BIT IDENTICAL (`torch.equal`).
    """
    model = _build_tiny_qwen2(device="cpu", dtype=torch.float16)
    gen = torch.Generator(device="cpu").manual_seed(20261229)

    seq_a = torch.randint(3, 250, (1, 192), generator=gen)

    # Sequence B: identical prefix [0..127], completely different future chunk [128..191]
    seq_b = seq_a.clone()
    seq_b[:, 128:] = ((seq_a[:, 128:] + 53) % 240) + 3
    assert not torch.equal(seq_a[:, 128:], seq_b[:, 128:])

    # Sequence C: identical prefix [0..99], perturbed token t=100 inside chunk 1 [64..127]
    seq_c = seq_a.clone()
    seq_c[:, 100] = ((seq_a[:, 100] + 71) % 240) + 3
    assert torch.equal(seq_a[:, :100], seq_c[:, :100])
    assert int(seq_a[0, 100].item()) != int(seq_c[0, 100].item())

    cache_a = PhysicalQuantizedKVCache(method=method, group_size=64, flush_policy="post_return_flush")
    cache_b = PhysicalQuantizedKVCache(method=method, group_size=64, flush_policy="post_return_flush")
    cache_c = PhysicalQuantizedKVCache(method=method, group_size=64, flush_policy="post_return_flush")

    logits_a = _stream_chunks_logits(model, seq_a, cache_a, chunk_size=64)
    logits_b = _stream_chunks_logits(model, seq_b, cache_b, chunk_size=64)
    logits_c = _stream_chunks_logits(model, seq_c, cache_c, chunk_size=64)

    # 1. Future-chunk counterfactual (A vs B): logits at all t < 128 are bit-for-bit identical
    assert torch.equal(logits_a[:, :128, :], logits_b[:, :128, :]), (
        f"{method}: future chunk [128..191] leaked into past logits [0..127]!"
    )
    assert not torch.equal(logits_a[:, 128:, :], logits_b[:, 128:, :]), (
        "Sanity check failed: perturbing future chunk should change future logits"
    )

    # 2. Intra-chunk counterfactual (A vs C, perturbed at t=100 inside chunk 1 [64..127]):
    #    logits at ALL t < 100 (both [0..63] AND [64..99]) are bit-for-bit identical!
    assert torch.equal(logits_a[:, :100, :], logits_c[:, :100, :]), (
        f"{method}: intra-chunk token t=100 leaked backward into logits t < 100!"
    )
    assert not torch.equal(logits_a[:, 100:128, :], logits_c[:, 100:128, :]), (
        "Sanity check failed: perturbing t=100 should affect logits at t >= 100"
    )

    # 3. Verify final storage audit after all 3 chunks (192 tokens = 3 * 64)
    assert cache_a.get_seq_length() == 192
    audit_a = cache_a.audit_storage_bytes()
    live_a = cache_a.inspect_live_tensors()
    assert live_a["total_walked_bytes"] == audit_a["total_stored_bytes"]
    if method != "fp16":
        assert audit_a["residual_fp16_bytes"] == 0
        assert audit_a["effective_total_bpw"] == pytest.approx(2.500, abs=1e-12)


@pytest.mark.parametrize("method", PER_TOKEN_COMPRESSED_METHODS)
def test_counterfactual_causality_immediate_policy_per_token_methods(method: str) -> None:
    """Per-token methods are strictly causal even under `flush_policy='immediate'` (R=0)."""
    model = _build_tiny_qwen2(device="cpu", dtype=torch.float16)
    gen = torch.Generator(device="cpu").manual_seed(31415)
    seq_a = torch.randint(3, 250, (1, 192), generator=gen)
    seq_c = seq_a.clone()
    seq_c[:, 100] = ((seq_a[:, 100] + 41) % 240) + 3

    cache_a = PhysicalQuantizedKVCache(method=method, group_size=64, flush_policy="immediate")
    cache_c = PhysicalQuantizedKVCache(method=method, group_size=64, flush_policy="immediate")

    logits_a = _stream_chunks_logits(model, seq_a, cache_a, chunk_size=64)
    logits_c = _stream_chunks_logits(model, seq_c, cache_c, chunk_size=64)

    assert torch.equal(logits_a[:, :100, :], logits_c[:, :100, :])
    assert not torch.equal(logits_a[:, 100:128, :], logits_c[:, 100:128, :])


@pytest.mark.parametrize("method", ("kivi_2bit", "chargedbits_v2_dualaxis"))
def test_counterfactual_negative_control_detects_premature_per_channel_leakage(method: str) -> None:
    """Negative control: proves our intra-chunk counterfactual test ACTUALLY catches
    backward leakage if a per-channel K quantizer compresses chunk 1 BEFORE scoring it.
    """
    model = _build_tiny_qwen2(device="cpu", dtype=torch.float16)
    gen = torch.Generator(device="cpu").manual_seed(20261229)
    seq_a = torch.randint(3, 250, (1, 128), generator=gen)
    seq_c = seq_a.clone()
    seq_c[:, 100] = ((seq_a[:, 100] + 71) % 240) + 3

    # Under `immediate`, chunk 1 [64..127] is quantized per-channel across all 64 tokens
    # BEFORE returning keys for scoring chunk 1 -> token t=100 leaks into positions [64..99]!
    cache_a = PhysicalQuantizedKVCache(method=method, group_size=64, flush_policy="immediate")
    cache_c = PhysicalQuantizedKVCache(method=method, group_size=64, flush_policy="immediate")

    logits_a = _stream_chunks_logits(model, seq_a, cache_a, chunk_size=64)
    logits_c = _stream_chunks_logits(model, seq_c, cache_c, chunk_size=64)

    assert torch.equal(logits_a[:, :64, :], logits_c[:, :64, :])
    assert not torch.equal(logits_a[:, 64:100, :], logits_c[:, 64:100, :]), (
        f"Negative control failed: expected premature per-channel quantization ({method}) to leak!"
    )


# ---------------------------------------------------------------------------
# 3. End-to-End HuggingFace `generate()` Compatibility Test (CPU & MPS)
# ---------------------------------------------------------------------------


def _run_hf_generate_check(method: str, device: str) -> None:
    model = _build_tiny_qwen2(device=device, dtype=torch.float16)
    gen = torch.Generator(device="cpu").manual_seed(555)
    prompt_len = 64
    max_new_tokens = 8
    prompt_ids = torch.randint(3, 250, (1, prompt_len), generator=gen).to(device)

    cache1 = PhysicalQuantizedKVCache(
        method=method,
        group_size=64,
        flush_policy="prefill_compress_decode_stream",
    )
    with torch.no_grad():
        out1 = model.generate(
            prompt_ids,
            cache=cache1,
            max_new_tokens=max_new_tokens,
            min_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    assert out1.shape == (1, prompt_len + max_new_tokens)
    assert torch.equal(out1[:, :prompt_len], prompt_ids)
    assert int(out1.min().item()) >= 0 and int(out1.max().item()) < 256

    # During greedy generation of 8 tokens, the final generated token is not fed back into forward,
    # so cache holds prompt_len + max_new_tokens - 1 = 71 tokens.
    expected_cached_len = prompt_len + max_new_tokens - 1
    assert cache1.get_seq_length() == expected_cached_len

    audit = cache1.audit_storage_bytes()
    live = cache1.inspect_live_tensors()
    assert live["passed"] is True
    assert live["total_walked_bytes"] == audit["total_stored_bytes"]
    assert audit["seq_len"] == expected_cached_len
    assert audit["num_layers"] == 2

    if method == "fp16":
        assert audit["effective_total_bpw"] == pytest.approx(16.0, abs=1e-12)
        assert audit["compression_ratio_vs_fp16"] == pytest.approx(1.0, abs=1e-12)
    else:
        assert audit["compressed_bpw"] == pytest.approx(2.500, abs=1e-12)
        k_axis, v_axis = get_kv_axes(method)
        if k_axis == "per_token" and v_axis == "per_token":
            assert audit["residual_fp16_bytes"] == 0
            assert audit["effective_total_bpw"] == pytest.approx(2.500, abs=1e-12)
            assert audit["compression_ratio_vs_fp16"] == pytest.approx(6.40, abs=1e-12)
        else:
            # 64 prompt tokens compressed at exact 2.500 bpw + 7 decode tokens explicitly in FP16 residual
            assert audit["residual_tokens_per_layer"] == max_new_tokens - 1
            expected_comp_bytes = 2 * 2 * ((1 * 2 * prompt_len * 64 * 20) // 64)
            expected_res_bytes = 2 * 2 * (1 * 2 * (max_new_tokens - 1) * 64 * 2)
            assert audit["compressed_total_bytes"] == expected_comp_bytes
            assert audit["residual_fp16_bytes"] == expected_res_bytes
            assert audit["total_stored_bytes"] == expected_comp_bytes + expected_res_bytes

    # Deterministic repeatability check
    cache2 = PhysicalQuantizedKVCache(
        method=method,
        group_size=64,
        flush_policy="prefill_compress_decode_stream",
    )
    with torch.no_grad():
        out2 = model.generate(
            prompt_ids,
            cache=cache2,
            max_new_tokens=max_new_tokens,
            min_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    assert torch.equal(out1, out2), f"{method} on {device}: greedy generate() was non-deterministic"


@pytest.mark.parametrize("method", ALL_METHODS)
def test_hf_generate_end_to_end_cpu(method: str) -> None:
    _run_hf_generate_check(method=method, device="cpu")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple MPS unavailable")
@pytest.mark.parametrize("method", ALL_METHODS)
def test_hf_generate_end_to_end_mps(method: str) -> None:
    _run_hf_generate_check(method=method, device="mps")


# ---------------------------------------------------------------------------
# 4. Red-Team Regression Guards (A03 & A08): MQA H=1 Storage Aliasing,
#    Hidden Non-Tensor Buffer Injection, and Fast-Fail group_size Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ("kivi_2bit", "chargedbits_v2_dualaxis", "chargedbits_v2_pure_hurwitz"))
def test_mqa_single_head_residual_flush_releases_untyped_storage(method: str) -> None:
    """Regression test for A03: on B=1, H=1 (MQA), slicing k_residual[:, :, n_flush:, :]
    with .contiguous() was a no-op retaining the full old untyped_storage(). With .clone(),
    untyped_storage().nbytes() MUST equal logical numel() * element_size() exactly.
    """
    cache = PhysicalQuantizedKVCache(
        method=method,
        group_size=64,
        flush_policy="prefill_compress_decode_stream",
    )
    k = torch.randn((1, 1, 65, 64), dtype=torch.float16)
    v = torch.randn((1, 1, 65, 64), dtype=torch.float16)
    cache.update(k, v, layer_idx=0)

    layer = cache.layers[0]
    assert layer.k_residual is not None and layer.v_residual is not None
    expected_res_bytes = 1 * 1 * 1 * 64 * 2  # 128 bytes
    assert layer.k_residual.numel() * layer.k_residual.element_size() == expected_res_bytes
    assert layer.k_residual.untyped_storage().nbytes() == expected_res_bytes
    assert layer.v_residual.untyped_storage().nbytes() == expected_res_bytes

    live = cache.inspect_live_tensors()
    assert live["passed"] is True
    assert live["storage_exact_match"] is True
    assert live["total_untyped_storage_bytes"] == live["total_walked_bytes"]


def test_inspect_live_tensors_blocks_injected_numpy_bytes_and_aliased_views() -> None:
    """Negative controls for A03: inspect_live_tensors() MUST reject injected np.ndarray,
    non-empty bytes/bytearray buffers, and aliased PyTorch views with oversized untyped_storage().
    """
    import numpy as np

    # 1. Injected numpy.ndarray
    cache_np = PhysicalQuantizedKVCache(method="chargedbits_v2_dualaxis", group_size=64)
    cache_np.update(torch.randn((1, 2, 64, 64), dtype=torch.float16), torch.randn((1, 2, 64, 64), dtype=torch.float16), 0)
    cache_np.layers[0]._smuggled_np = np.zeros((1, 2, 64, 64), dtype=np.float32)
    with pytest.raises(AssertionError, match="Forbidden live tensors|numpy.ndarray"):
        cache_np.inspect_live_tensors()

    # 2. Injected non-empty bytes buffer
    cache_b = PhysicalQuantizedKVCache(method="chargedbits_v2_dualaxis", group_size=64)
    cache_b.update(torch.randn((1, 2, 64, 64), dtype=torch.float16), torch.randn((1, 2, 64, 64), dtype=torch.float16), 0)
    cache_b.layers[0]._smuggled_bytes = b"\x00" * 4096
    with pytest.raises(AssertionError, match="Forbidden live tensors|raw binary buffer"):
        cache_b.inspect_live_tensors()

    # 3. Aliased tensor view retaining oversized untyped_storage()
    cache_v = PhysicalQuantizedKVCache(method="chargedbits_v2_dualaxis", group_size=64)
    cache_v.update(torch.randn((1, 1, 64, 64), dtype=torch.float16), torch.randn((1, 1, 64, 64), dtype=torch.float16), 0)
    big = torch.randn((1, 1, 65, 64), dtype=torch.float16)
    cache_v.layers[0].k_residual = big[:, :, 64:, :]  # view keeping 8320 B storage for 128 B logical!
    cache_v.layers[0].v_residual = big[:, :, 64:, :].clone()
    with pytest.raises(AssertionError, match="untyped_storage|Forbidden live tensors"):
        cache_v.inspect_live_tensors()


@pytest.mark.parametrize("method", ("kivi_2bit", "chargedbits_v0", "chargedbits_v2_dualaxis", "chargedbits_v2_pure_hurwitz"))
def test_cache_init_fails_fast_on_incompatible_group_size(method: str) -> None:
    """Regression test for A08: incompatible group_size raises ValueError in __init__ immediately."""
    with pytest.raises(ValueError, match="native block size"):
        PhysicalQuantizedKVCache(method=method, group_size=32, flush_policy="post_return_flush")
