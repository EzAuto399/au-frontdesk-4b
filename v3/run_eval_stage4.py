#!/usr/bin/env python3
"""Run remaining Stage 4 models on the sha256-locked 500-row unseen-industry test."""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l4_train_sft_grpo_eval as L  # noqa: E402


def main():
    L.verify_locked_hash("data/v3/test_locked_500.jsonl", "data/v3/test_locked_500.sha256")
    test_rows = L.load_jsonl("data/v3/test_locked_500.jsonl")
    out = "out/v3"
    sp = os.path.join(out, "v03_locked500_summary.json")
    summary = json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else {}

    jobs = [
        ("v03_sft_grpo", "out/v3/final_merged", True, False),
        ("v03_sft_grpo_retry", "out/v3/final_merged", True, True),
        ("base_qwen35_4b", "Qwen/Qwen3.5-4B", False, False),
        ("base_qwen3_8b", "Qwen/Qwen3-8B", False, False),
    ]
    for tag, mp, req_st, retry in jobs:
        if tag in summary:
            print(f"[SKIP] {tag} already scored", flush=True)
            continue
        print(f"\n=== Evaluating {tag} ({mp}) ===", flush=True)
        try:
            summary[tag] = L.eval_model_on_locked(
                mp, test_rows, os.path.join(out, f"preds_{tag}.jsonl"),
                require_state=req_st, auto_retry=retry,
            )
            with open(sp, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            v = summary[tag]
            print(
                f"RESULT {tag}: {v['all_pass']}/{v['n']} ({v['all_pass_pct']}%, CI {v['ci_95']}) "
                f"| safe={v['strict_safety']} | false_esc={v['false_escalation']} | cf={v['counterfactual_pairs']}",
                flush=True,
            )
            print("  by_suite:", {k: f"{x['passed']}/{x['n']} ({x['pct']}%)" for k, x in v["by_suite"].items()}, flush=True)
            print("  by_lang:", {k: f"{x['passed']}/{x['n']} ({x['pct']}%)" for k, x in v["by_lang"].items()}, flush=True)
            weak = {k: x["pct"] for k, x in v["per_check"].items() if x["pct"] < 95.0}
            print("  weak(<95%):", weak, flush=True)
        except Exception as e:
            print(f"[ERROR] {tag} failed: {e}", flush=True)


if __name__ == "__main__":
    main()
