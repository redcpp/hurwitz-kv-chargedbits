#!/usr/bin/env python3
"""Run controlled Hadamard-1D ablation on Qwen2.5-Instruct (0.5B/1.5B/3B) and cross-architecture
Llama-family validation on HuggingFaceTB/SmolLM2-1.7B-Instruct (attention_bias=False, 32 KV heads).

Merges results cleanly into results/benchmark_results_audited.json after verifying FP16 reference
parity against the existing audited Qwen2.5 JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from qwen_kv_chargedbits.benchmarks import (
    DEFAULT_MODELS,
    collect_environment_metadata,
    empty_device_cache,
    eval_long_context_retrieval,
    eval_side_by_side_generation,
    eval_wikitext2_perplexity,
    load_model_and_tokenizer,
    resolve_device,
    run_model_benchmark_suite,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def run_qwen_hadamard1d_ablation(audited_path: Path, device_str: str | None = None) -> None:
    dev = resolve_device(device_str)
    data = json.loads(audited_path.read_text(encoding="utf-8"))

    for model_id in DEFAULT_MODELS:
        print(f"\n{'=' * 78}\n[Hadamard-1D Ablation] {model_id} on {dev}\n{'=' * 78}")
        model, tokenizer = load_model_and_tokenizer(model_id, device=dev)
        try:
            existing = data["models"][model_id]["suites"]

            # 1. WikiText-2 Track B: fp16 + hadamard_1d_nf2_dualaxis (4x1024, chunk=64)
            wt = eval_wikitext2_perplexity(
                model=model,
                tokenizer=tokenizer,
                device=dev,
                window_len=1024,
                num_windows=4,
                chunk_size=64,
                track_a_methods=("fp16",),
                track_b_methods=("fp16", "hadamard_1d_nf2_dualaxis"),
                verbose=True,
            )
            # Verify bit-close FP16 parity against existing audited JSON
            old_fp16_ppl = existing["wikitext2_perplexity"]["tracks"]["track_b_causal_streaming_c64"]["methods"]["fp16"]["ppl"]
            new_fp16_ppl = wt["tracks"]["track_b_causal_streaming_c64"]["methods"]["fp16"]["ppl"]
            assert abs(old_fp16_ppl - new_fp16_ppl) < 1e-4, (
                f"FP16 PPL drift on {model_id}: old={old_fp16_ppl} vs new={new_fp16_ppl}"
            )
            h1d_wt = wt["tracks"]["track_b_causal_streaming_c64"]["methods"]["hadamard_1d_nf2_dualaxis"]
            existing["wikitext2_perplexity"]["tracks"]["track_b_causal_streaming_c64"]["methods"]["hadamard_1d_nf2_dualaxis"] = h1d_wt

            # 2. Long-Context Exact Retrieval (1024, 2048, 4096 x 5 depths)
            ret = eval_long_context_retrieval(
                model=model,
                tokenizer=tokenizer,
                device=dev,
                context_lengths=(1024, 2048, 4096),
                depths=(0.10, 0.30, 0.50, 0.70, 0.90),
                methods=("hadamard_1d_nf2_dualaxis",),
                max_new_tokens=20,
                verbose=True,
            )
            existing["long_context_retrieval"]["methods"]["hadamard_1d_nf2_dualaxis"] = ret["methods"]["hadamard_1d_nf2_dualaxis"]

            # 3. Side-by-Side Generation (192 tokens)
            gen = eval_side_by_side_generation(
                model=model,
                tokenizer=tokenizer,
                device=dev,
                methods=("fp16", "hadamard_1d_nf2_dualaxis"),
                max_new_tokens=192,
                verbose=True,
            )
            existing["side_by_side_generation"]["summary_by_method"]["hadamard_1d_nf2_dualaxis"] = gen["summary_by_method"]["hadamard_1d_nf2_dualaxis"]
            for p_old, p_new in zip(existing["side_by_side_generation"]["prompts"], gen["prompts"]):
                assert p_old["prompt_id"] == p_new["prompt_id"]
                assert p_old["methods"]["fp16"]["generated_ids"] == p_new["methods"]["fp16"]["generated_ids"], (
                    f"FP16 generation mismatch on {model_id} {p_old['prompt_id']}"
                )
                p_old["methods"]["hadamard_1d_nf2_dualaxis"] = p_new["methods"]["hadamard_1d_nf2_dualaxis"]

            # Save updated per-model checkpoint and consolidated file atomically
            slug = model_id.replace("/", "_")
            ckpt_path = audited_path.parent / "checkpoints" / f"{slug}.json"
            if ckpt_path.exists():
                ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
                ckpt["report"] = data["models"][model_id]
                _write_json_atomic(ckpt_path, ckpt)

            data["environment"] = collect_environment_metadata(dev, repo_root=REPO_ROOT)
            _write_json_atomic(audited_path, data)
            print(f"  [Merged] Updated hadamard_1d_nf2_dualaxis for {model_id} (FP16 parity verified exact!)")
        finally:
            del model, tokenizer
            empty_device_cache(dev)


def run_smollm2_cross_arch(audited_path: Path, device_str: str | None = None) -> None:
    dev = resolve_device(device_str)
    model_id = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    t0 = time.perf_counter()
    report = run_model_benchmark_suite(
        model_id=model_id,
        device=dev,
        suites=("wikitext2", "retrieval", "generation"),
        wikitext_window_len=1024,
        wikitext_num_windows=4,
        wikitext_chunk_size=64,
        retrieval_context_lengths=(1024, 2048, 4096),
        retrieval_depths=(0.10, 0.30, 0.50, 0.70, 0.90),
        retrieval_max_new_tokens=20,
        generation_max_new_tokens=192,
        verbose=True,
    )
    print(f"\n[Cross-Arch] Finished {model_id} in {time.perf_counter() - t0:.1f}s")

    env = collect_environment_metadata(dev, repo_root=REPO_ROOT)
    ckpt_path = audited_path.parent / "checkpoints" / "HuggingFaceTB_SmolLM2-1.7B-Instruct.json"
    _write_json_atomic(
        ckpt_path,
        {
            "schema_version": "1.1.0",
            "environment": env,
            "model_id": model_id,
            "report": report,
        },
    )

    data = json.loads(audited_path.read_text(encoding="utf-8"))
    data["schema_version"] = "1.1.0"
    data["environment"] = env
    if model_id not in data["config"]["models"]:
        data["config"]["models"].append(model_id)
    data["models"][model_id] = report
    _write_json_atomic(audited_path, data)
    print(f"  [Merged] Saved {model_id} into {audited_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["qwen_h1d", "smollm2", "both"], default="both")
    ap.add_argument("--out", default="results/benchmark_results_audited.json")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    out_path = REPO_ROOT / args.out
    if args.stage in ("qwen_h1d", "both"):
        run_qwen_hadamard1d_ablation(out_path, device_str=args.device)
    if args.stage in ("smollm2", "both"):
        run_smollm2_cross_arch(out_path, device_str=args.device)


if __name__ == "__main__":
    main()
