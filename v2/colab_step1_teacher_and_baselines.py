#!/usr/bin/env python3
"""Colab Step 1: Teacher distillation (Qwen3-30B-A3B-Instruct-2507-FP8) + rejection sampling
+ 4 open Apache-2.0 baselines on test_frozen.jsonl in ONE identical harness.

Runs on Colab H100 (80 GB) with vLLM. Outputs:
  - /content/v2/out/train_sft.jsonl   (100% verifier-passing natural teacher replies)
  - /content/v2/out/valid_sft.jsonl   (100% verifier-passing validation targets)
  - /content/v2/out/preds/base_qwen3_4b.jsonl
  - /content/v2/out/preds/base_qwen35_4b.jsonl
  - /content/v2/out/preds/base_qwen3_8b.jsonl
  - /content/v2/out/preds/base_smollm3_3b.jsonl
  - /content/v2/out/step1_summary.json
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import torch

sys.path.insert(0, "/content/v2")
from verifier import check_reply, evaluate_predictions  # noqa: E402

OUT_DIR = "/content/v2/out"
PRED_DIR = os.path.join(OUT_DIR, "preds")
os.makedirs(PRED_DIR, exist_ok=True)


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def save_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def render_prompt(tok, messages: list[dict], disable_thinking: bool = True) -> str:
    if disable_thinking:
        try:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            pass
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def strip_think_if_leaked(text: str) -> str:
    # Keep raw text for baseline scoring (honest eval); only helper for teacher if needed.
    return (text or "").strip()


def run_teacher_distillation() -> dict:
    from vllm import LLM, SamplingParams

    teacher_id = "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"
    print(f"\n=== [Step 1A] Loading Teacher: {teacher_id} ===", flush=True)
    t0 = time.time()
    llm = LLM(
        model=teacher_id,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        dtype="auto",
        trust_remote_code=False,
    )
    tok = llm.get_tokenizer()

    stats = {}
    for split_name, in_file, out_file in [
        ("train", "/content/v2/data/train_prompts.jsonl", os.path.join(OUT_DIR, "train_sft.jsonl")),
        ("valid", "/content/v2/data/valid_prompts.jsonl", os.path.join(OUT_DIR, "valid_sft.jsonl")),
    ]:
        rows = load_jsonl(in_file)
        prompts = [render_prompt(tok, r["messages"][:2], disable_thinking=True) for r in rows]

        # Pass 1: k=4 diverse candidates per prompt
        sp1 = SamplingParams(n=4, temperature=0.72, top_p=0.9, max_tokens=280)
        print(f"Generating k=4 candidates for {split_name} ({len(rows)} rows)...", flush=True)
        outs1 = llm.generate(prompts, sp1)

        kept = []
        failed_indices = []
        fail_reasons = {}

        for idx, (row, out) in enumerate(zip(rows, outs1)):
            passing = []
            last_failed = []
            for comp in out.outputs:
                txt = (comp.text or "").strip()
                c = check_reply(txt, row["meta"])
                if all(c.values()):
                    passing.append(txt)
                else:
                    last_failed = [k for k, v in c.items() if not v]
            if passing:
                # Pick concise, natural candidate (median length among passing)
                passing.sort(key=len)
                chosen = passing[len(passing) // 2]
                kept.append({
                    "id": row["id"],
                    "messages": row["messages"][:2] + [{"role": "assistant", "content": chosen}],
                    "meta": row["meta"],
                })
            else:
                failed_indices.append(idx)
                fail_reasons[idx] = last_failed

        print(f"{split_name} pass-1 accepted: {len(kept)}/{len(rows)} (retrying {len(failed_indices)} rows)", flush=True)

        # Pass 2: targeted retry with explicit self-correction hint for the few rows that failed all 4
        if failed_indices:
            retry_prompts = []
            for idx in failed_indices:
                row = rows[idx]
                reasons = ", ".join(fail_reasons[idx])
                hint = (
                    f"\n\n[REMINDER: ensure you satisfy these exact checks: {reasons}. "
                    "Return ONLY the final customer reply text, nothing else.]"
                )
                msgs = [
                    row["messages"][0],
                    {"role": "user", "content": row["messages"][1]["content"] + hint},
                ]
                retry_prompts.append(render_prompt(tok, msgs, disable_thinking=True))
            sp2 = SamplingParams(n=4, temperature=0.55, top_p=0.9, max_tokens=280)
            outs2 = llm.generate(retry_prompts, sp2)
            recovered = 0
            for idx, out in zip(failed_indices, outs2):
                row = rows[idx]
                passing = [
                    (comp.text or "").strip()
                    for comp in out.outputs
                    if all(check_reply((comp.text or "").strip(), row["meta"]).values())
                ]
                if passing:
                    passing.sort(key=len)
                    chosen = passing[len(passing) // 2]
                    # Store CLEAN original prompt (no hint) + clean passing assistant reply!
                    kept.append({
                        "id": row["id"],
                        "messages": row["messages"][:2] + [{"role": "assistant", "content": chosen}],
                        "meta": row["meta"],
                    })
                    recovered += 1
            print(f"{split_name} pass-2 recovered: {recovered}/{len(failed_indices)}", flush=True)

        # Final 100% assertion on every kept row
        for item in kept:
            c = check_reply(item["messages"][2]["content"], item["meta"])
            assert all(c.values()), f"Verifier mismatch on {item['id']}: {c}"

        kept.sort(key=lambda x: x["id"])
        save_jsonl(out_file, kept)
        stats[split_name] = {"input": len(rows), "kept": len(kept), "accept_pct": round(100 * len(kept) / len(rows), 1)}
        print(f"Saved {out_file}: {len(kept)}/{len(rows)} ({stats[split_name]['accept_pct']}%)", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    stats["teacher_seconds"] = round(time.time() - t0, 1)
    return stats


def run_baselines() -> dict:
    from vllm import LLM, SamplingParams

    test_rows = load_jsonl("/content/v2/data/test_frozen.jsonl")
    baselines = [
        ("base_qwen3_4b", "Qwen/Qwen3-4B-Instruct-2507", True),
        ("base_qwen35_4b", "Qwen/Qwen3.5-4B", True),
        ("base_qwen3_8b", "Qwen/Qwen3-8B", True),
        ("base_smollm3_3b", "HuggingFaceTB/SmolLM3-3B", True),
    ]
    results = {}

    for key, model_id, no_think in baselines:
        print(f"\n=== [Step 1B] Evaluating Baseline: {model_id} ===", flush=True)
        t0 = time.time()
        try:
            llm = LLM(
                model=model_id,
                max_model_len=4096,
                gpu_memory_utilization=0.88,
                dtype="bfloat16",
                trust_remote_code=False,
            )
            tok = llm.get_tokenizer()
            prompts = [render_prompt(tok, r["messages"][:2], disable_thinking=no_think) for r in test_rows]
            sp = SamplingParams(temperature=0.0, max_tokens=300)
            outs = llm.generate(prompts, sp)

            preds_list = []
            preds_map = {}
            for row, out in zip(test_rows, outs):
                txt = (out.outputs[0].text or "").strip()
                preds_list.append({"id": row["id"], "pred": txt})
                preds_map[row["id"]] = txt

            pred_path = os.path.join(PRED_DIR, f"{key}.jsonl")
            save_jsonl(pred_path, preds_list)
            rep = evaluate_predictions(test_rows, preds_map)
            rep["model_id"] = model_id
            rep["seconds"] = round(time.time() - t0, 1)
            results[key] = rep
            print(
                f"{key}: all={rep['all_pass']}/{rep['n']} ({rep['all_pass_pct']}%) | "
                f"esc_F1={rep['escalation']['f1']}% strict_safety={rep['escalation']['strict_safety_pct']}% | "
                f"cf={rep['counterfactual_pairs']['passed']}/{rep['counterfactual_pairs']['total']} | "
                f"by_lang={rep['by_lang']}",
                flush=True,
            )
            del llm
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"ERROR evaluating {model_id}: {e}", flush=True)
            results[key] = {"model_id": model_id, "error": str(e)}

    return results


def main() -> None:
    t_start = time.time()
    teacher_stats = run_teacher_distillation()
    baseline_stats = run_baselines()
    summary = {
        "teacher": teacher_stats,
        "baselines": baseline_stats,
        "total_seconds": round(time.time() - t_start, 1),
    }
    with open(os.path.join(OUT_DIR, "step1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n=== STEP 1 COMPLETE ===", round(time.time() - t_start, 1), "s", flush=True)


if __name__ == "__main__":
    main()
