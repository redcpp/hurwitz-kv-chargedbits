#!/usr/bin/env python3
"""Run all audited physical KV-cache benchmarks across Qwen2.5-Instruct models.

Usage examples:
  uv run python scripts/run_all_benchmarks.py --quick --models Qwen/Qwen2.5-0.5B-Instruct
  uv run python scripts/run_all_benchmarks.py
  uv run python scripts/run_all_benchmarks.py --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct --out results/custom.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from qwen_kv_chargedbits.benchmarks import (
    DEFAULT_MODELS,
    run_scaling_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_repo_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _print_consolidated_summary(results: dict[str, Any]) -> None:
    print("\n" + "=" * 86)
    print("CONSOLIDATED AUDITED BENCHMARK SUMMARY")
    print("=" * 86)
    env = results["environment"]
    print(
        f"Hardware: {env.get('cpu_brand')} | RAM: {env.get('ram_gb')} GB | "
        f"Device: {env.get('device')} | Torch: {env.get('torch_version')} | "
        f"Transformers: {env.get('transformers_version')}"
    )
    print(f"Codebook SHA-256 (VQ .npy): {env['codebook_sha256']['hurwitz_4d_vq_npy_file_sha256'][:16]}...")
    print(f"Codebook SHA-256 (VQ f64) : {env['codebook_sha256']['hurwitz_4d_vq_256x4_f64'][:16]}...")
    print(f"Static O(1) Constants     : {env['static_o1_constants_bytes']['chargedbits_v2_dualaxis_fundamental_bytes']:,} B fundamental / {env['static_o1_constants_bytes']['all_methods_cached_device_assets_bytes']:,} B cached")

    for model_id, mrep in results["models"].items():
        info = mrep["model_info"]
        print(
            f"\n>>> {model_id} "
            f"(layers={info['num_hidden_layers']}, kv_heads={info['num_key_value_heads']}, "
            f"head_dim={info['head_dim']}, time={mrep['total_model_wall_time_s']}s)"
        )
        suites = mrep.get("suites", {})

        wt = suites.get("wikitext2_perplexity")
        if wt:
            for track_name, track_data in wt["tracks"].items():
                print(f"  WikiText-2 [{track_name}] ({wt['num_windows']}x{wt['window_len']}, chunk={wt['chunk_size']}):")
                for method, md in track_data["methods"].items():
                    dp = md["delta_ppl_vs_fp16"]
                    dp_s = f"{dp:+.4f}" if dp is not None else "n/a"
                    bpw = md["end_of_window_storage_audit"]["effective_total_bpw"]
                    ratio = md["end_of_window_storage_audit"]["compression_ratio_vs_fp16"]
                    print(
                        f"    {method:<28s} PPL={md['ppl']:8.4f} (dPPL={dp_s:>8s}) "
                        f"KL={md['mean_kl_vs_fp16']:7.4f} top1={md['top1_agreement_vs_fp16']*100:5.1f}% "
                        f"bpw={bpw:6.3f} ({ratio:4.2f}x)"
                    )

        ret = suites.get("long_context_retrieval")
        if ret:
            print(f"  Long-Context Passkey Retrieval (lengths={ret['context_lengths']}, depths={ret['depths']}):")
            for method, md in ret["methods"].items():
                by_len = " ".join(f"L={k}:{v*100:5.1f}%" for k, v in md["accuracy_by_context_len"].items())
                print(
                    f"    {method:<28s} overall={md['overall_accuracy']*100:5.1f}% "
                    f"({md['total_hits']:2d}/{md['total_trials']:2d}) | {by_len}"
                )

        gen = suites.get("side_by_side_generation")
        if gen:
            print(f"  Side-by-Side Generation (prompts={gen['num_prompts']}, max_new_tokens={gen['max_new_tokens']}):")
            for method, sd in gen["summary_by_method"].items():
                print(
                    f"    {method:<28s} mean_ROUGE-L={sd['mean_rouge_l_f1_vs_fp16']:.4f} "
                    f"mean_tokEM={sd['mean_token_exact_match_pct']:5.1f}% "
                    f"mean_prefix={sd['mean_prefix_exact_match_tokens']:5.1f} tok"
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run audited physical KV-cache benchmarks for ChargedBits-v2 on Qwen2.5-Instruct."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="HuggingFace model IDs to benchmark sequentially.",
    )
    parser.add_argument(
        "--out",
        default="results/benchmark_results_audited.json",
        help="Consolidated output JSON path (relative to repo root or absolute).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Directory for incremental per-model JSON checkpoints (defaults to <out_dir>/checkpoints).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Target device ('mps', 'cuda', 'cpu'). Defaults to auto-detection.",
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=["wikitext2", "retrieval", "generation"],
        default=["wikitext2", "retrieval", "generation"],
        help="Subset of benchmark suites to execute.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke-test mode (1x256 WikiText-2, L=[256,512] retrieval at 3 depths, 32-tok generation).",
    )
    parser.add_argument("--wikitext-windows", type=int, default=None, help="Override WikiText-2 num_windows.")
    parser.add_argument("--wikitext-window-len", type=int, default=None, help="Override WikiText-2 window_len.")
    parser.add_argument(
        "--retrieval-lengths",
        type=int,
        nargs="+",
        default=None,
        help="Override exact retrieval prompt lengths (multiples of 64).",
    )
    parser.add_argument(
        "--gen-max-new-tokens",
        type=int,
        default=None,
        help="Override max_new_tokens for side-by-side generation.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-step progress logs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.quick:
        wt_windows = 1
        wt_window_len = 256
        ret_lengths = [256, 512]
        ret_depths = [0.10, 0.50, 0.90]
        ret_max_new = 16
        gen_max_new = 32
    else:
        wt_windows = 4
        wt_window_len = 1024
        ret_lengths = [1024, 2048, 4096]
        ret_depths = [0.10, 0.30, 0.50, 0.70, 0.90]
        ret_max_new = 20
        gen_max_new = 192

    if args.wikitext_windows is not None:
        wt_windows = args.wikitext_windows
    if args.wikitext_window_len is not None:
        wt_window_len = args.wikitext_window_len
    if args.retrieval_lengths is not None:
        ret_lengths = args.retrieval_lengths
    if args.gen_max_new_tokens is not None:
        gen_max_new = args.gen_max_new_tokens

    out_path = _resolve_repo_path(args.out)
    ckpt_dir = _resolve_repo_path(args.checkpoint_dir) if args.checkpoint_dir is not None else None

    results = run_scaling_benchmark(
        models=args.models,
        out_path=out_path,
        checkpoint_dir=ckpt_dir,
        device=args.device,
        suites=args.suites,
        wikitext_window_len=wt_window_len,
        wikitext_num_windows=wt_windows,
        wikitext_chunk_size=64,
        retrieval_context_lengths=ret_lengths,
        retrieval_depths=ret_depths,
        retrieval_max_new_tokens=ret_max_new,
        generation_max_new_tokens=gen_max_new,
        repo_root=REPO_ROOT,
        verbose=not args.quiet,
    )

    _print_consolidated_summary(results)
    print(f"\nSaved audited benchmark results to: {out_path}")


if __name__ == "__main__":
    main()
