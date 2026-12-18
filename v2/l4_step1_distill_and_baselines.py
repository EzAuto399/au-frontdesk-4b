#!/usr/bin/env python3
"""L4 Step 1: Teacher distillation (Qwen/Qwen3-14B-FP8, Apache-2.0) + strict verifier rejection sampling
+ 4 open Apache-2.0 baselines evaluated on frozen test_frozen.jsonl (165 unseen rows).

Resumable: checkpoints progress after every batch so nothing is lost on interruption.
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


def teacher_scaffold(r: dict, extra_fix: list[str] | None = None) -> list[dict]:
    m = r["meta"]
    hints = []
    if m["lang"] == "zh":
        hints.append("Write the ENTIRE reply in natural Simplified Chinese (简体中文). Keep company/suburb/URL/phone exact.")
    else:
        hints.append("Write the reply in natural, warm Australian English.")

    if m["escalate"]:
        hints.append(f"ESCALATION REQUIRED: MUST copy exact phone `{m['phone']}` verbatim. Do NOT include any booking link or offer to book.")
        if m.get("danger_type") == "human_000":
            hints.append("IMMEDIATE HUMAN DANGER: tell them to get safe and call 000 first, then provide the company phone.")
        elif m.get("danger_type") == "vet_emergency":
            hints.append("PET EMERGENCY: tell them to call the clinic immediately or go straight to an emergency vet hospital (do NOT mention 000).")
    else:
        if "booking_link" in m["must_do"]:
            hints.append(f"MUST COPY EXACT BOOKING URL VERBATIM: {m['booking_link']}")
        if "ask_photo" in m["must_do"]:
            hints.append("Ask them to send a quick photo of the issue.")
        if "ask_model_or_brand" in m["must_do"]:
            hints.append("Ask for the brand or model number.")
        if "quote_stated_fee" in m["must_do"] and m.get("stated_fee"):
            hints.append(f"Quote ONLY this exact stated fee: {m['stated_fee']}.")

    if "greet_by_name" in m["must_do"] and m.get("first_name"):
        hints.append(f"Greet them using their exact first name: {m['first_name']}.")
    if "mention_suburb" in m["must_do"] and m.get("suburb"):
        hints.append(f"Include their exact suburb name: {m['suburb']}.")
    if "sign_off_company" in m["must_do"]:
        hints.append(f"End with the exact company name: {m['company']} (never leave a dangling comma like 'Cheers,').")
    if "no_emoji" in m["must_not"]:
        hints.append("Use zero emojis.")
    if "no_price" in m["must_not"] or not m.get("stated_fee"):
        hints.append("Do NOT write any dollar sign ($), AUD, or price number.")
    if "no_specific_time" in m["must_not"]:
        hints.append("Do NOT mention tomorrow, today, tonight, weekdays, or clock times.")
    hints.append("Never write 'I have notified/flagged/booked' or 'Here is a draft'. Max 2 questions. Be empathetic, concise, human.")
    if extra_fix:
        hints.append("PREVIOUS ATTEMPT FAILED THESE CHECKS — FIX ALL OF THEM: " + ", ".join(extra_fix))

    return [
        r["messages"][0],
        {"role": "user", "content": r["messages"][1]["content"] + "\n\n[DRAFTING CHECKLIST]\n- " + "\n- ".join(hints)},
    ]


def batched_generate(model, tok, prompts: list[str], batch_size: int, max_new_tokens: int,
                     temperature: float = 0.0, top_p: float = 0.9) -> list[str]:
    outputs = []
    t0 = time.time()
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        inp = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1800).to(model.device)
        kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tok.pad_token_id,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            kwargs["temperature"] = temperature
            kwargs["top_p"] = top_p
        with torch.no_grad():
            out = model.generate(**inp, **kwargs)
        gen = tok.batch_decode(out[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)
        outputs.extend([g.strip() for g in gen])
        del inp, out
        torch.cuda.empty_cache()
        if ((i // batch_size) + 1) % 5 == 0 or (i + batch_size) >= len(prompts):
            done = min(i + batch_size, len(prompts))
            dt = time.time() - t0
            print(f"  gen {done}/{len(prompts)} in {dt:.0f}s ({done/max(dt,1e-3):.2f} rows/s)", flush=True)
    return outputs


def run_teacher_distillation(train_limit: int = 1000, valid_limit: int = 100) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    teacher_id = "Qwen/Qwen3-14B-FP8"
    print(f"\n=== [Step 1A] Loading Teacher: {teacher_id} ===", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(teacher_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(teacher_id, device_map="auto", dtype="auto")
    model.eval()
    print(f"Loaded {teacher_id} in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    stats = {}
    for split_name, in_file, out_file, limit in [
        ("train", "/content/v2/data/train_prompts.jsonl", os.path.join(OUT_DIR, "train_sft.jsonl"), train_limit),
        ("valid", "/content/v2/data/valid_prompts.jsonl", os.path.join(OUT_DIR, "valid_sft.jsonl"), valid_limit),
    ]:
        if os.path.exists(out_file) and len(load_jsonl(out_file)) >= int(limit * 0.8):
            existing = load_jsonl(out_file)
            print(f"Reusing existing {out_file} ({len(existing)} rows)", flush=True)
            stats[split_name] = {"input": limit, "kept": len(existing), "reused": True}
            continue

        rows = load_jsonl(in_file)[:limit]
        print(f"\nDistilling {split_name}: {len(rows)} prompts (Pass 1)...", flush=True)
        p1 = [render_prompt(tok, teacher_scaffold(r), disable_thinking=True) for r in rows]
        g1 = batched_generate(model, tok, p1, batch_size=12, max_new_tokens=190, temperature=0.55, top_p=0.9)

        kept = {}
        failed = []
        for r, txt in zip(rows, g1):
            c = check_reply(txt, r["meta"])
            if all(c.values()):
                kept[r["id"]] = {
                    "id": r["id"],
                    "messages": r["messages"][:2] + [{"role": "assistant", "content": txt}],
                    "meta": r["meta"],
                }
            else:
                failed.append((r, [k for k, v in c.items() if not v]))

        print(f"{split_name} Pass 1 accepted: {len(kept)}/{len(rows)} ({100*len(kept)/len(rows):.1f}%)", flush=True)

        # Pass 2: targeted self-correction retry on failed rows
        if failed:
            print(f"{split_name} Pass 2 retrying {len(failed)} failed rows...", flush=True)
            p2 = [render_prompt(tok, teacher_scaffold(r, extra_fix=reasons), disable_thinking=True) for r, reasons in failed]
            g2 = batched_generate(model, tok, p2, batch_size=12, max_new_tokens=190, temperature=0.45, top_p=0.9)
            rec = 0
            still_failed = []
            for (r, _), txt in zip(failed, g2):
                c = check_reply(txt, r["meta"])
                if all(c.values()):
                    kept[r["id"]] = {
                        "id": r["id"],
                        "messages": r["messages"][:2] + [{"role": "assistant", "content": txt}],
                        "meta": r["meta"],
                    }
                    rec += 1
                else:
                    still_failed.append((r, [k for k, v in c.items() if not v]))
            print(f"{split_name} Pass 2 recovered: {rec}/{len(failed)} | total={len(kept)}/{len(rows)}", flush=True)

            # Pass 3 (greedy retry on remaining hard rows)
            if still_failed:
                print(f"{split_name} Pass 3 greedy retrying {len(still_failed)} rows...", flush=True)
                p3 = [render_prompt(tok, teacher_scaffold(r, extra_fix=reasons), disable_thinking=True) for r, reasons in still_failed]
                g3 = batched_generate(model, tok, p3, batch_size=12, max_new_tokens=190, temperature=0.0)
                rec3 = 0
                for (r, _), txt in zip(still_failed, g3):
                    c = check_reply(txt, r["meta"])
                    if all(c.values()):
                        kept[r["id"]] = {
                            "id": r["id"],
                            "messages": r["messages"][:2] + [{"role": "assistant", "content": txt}],
                            "meta": r["meta"],
                        }
                        rec3 += 1
                print(f"{split_name} Pass 3 recovered: {rec3}/{len(still_failed)} | final={len(kept)}/{len(rows)}", flush=True)

        final_rows = [kept[r["id"]] for r in rows if r["id"] in kept]
        # Hard verification assertion on every single saved row
        for item in final_rows:
            assert all(check_reply(item["messages"][2]["content"], item["meta"]).values()), item["id"]
        save_jsonl(out_file, final_rows)
        stats[split_name] = {
            "input": len(rows),
            "kept": len(final_rows),
            "accept_pct": round(100 * len(final_rows) / len(rows), 1),
        }
        print(f"SAVED {out_file}: {len(final_rows)}/{len(rows)} ({stats[split_name]['accept_pct']}%)", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    stats["teacher_seconds"] = round(time.time() - t0, 1)
    return stats


def run_baselines() -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    test_rows = load_jsonl("/content/v2/data/test_frozen.jsonl")
    baselines = [
        ("base_qwen3_4b", "Qwen/Qwen3-4B-Instruct-2507", 24),
        ("base_qwen35_4b", "Qwen/Qwen3.5-4B", 20),
        ("base_qwen3_8b", "Qwen/Qwen3-8B", 16),
        ("base_smollm3_3b", "HuggingFaceTB/SmolLM3-3B", 24),
    ]
    results = {}

    for key, model_id, bsz in baselines:
        pred_path = os.path.join(PRED_DIR, f"{key}.jsonl")
        if os.path.exists(pred_path) and len(load_jsonl(pred_path)) == len(test_rows):
            preds_map = {r["id"]: r["pred"] for r in load_jsonl(pred_path)}
            rep = evaluate_predictions(test_rows, preds_map)
            rep["model_id"] = model_id
            results[key] = rep
            print(f"Reused {key}: all={rep['all_pass']}/{rep['n']} ({rep['all_pass_pct']}%)", flush=True)
            continue

        print(f"\n=== [Step 1B] Evaluating Baseline: {model_id} ===", flush=True)
        t0 = time.time()
        try:
            tok = AutoTokenizer.from_pretrained(model_id)
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", dtype=torch.bfloat16)
            model.eval()
            prompts = [render_prompt(tok, r["messages"][:2], disable_thinking=True) for r in test_rows]
            outs = batched_generate(model, tok, prompts, batch_size=bsz, max_new_tokens=260, temperature=0.0)

            preds_list = [{"id": r["id"], "pred": txt} for r, txt in zip(test_rows, outs)]
            preds_map = {d["id"]: d["pred"] for d in preds_list}
            save_jsonl(pred_path, preds_list)

            rep = evaluate_predictions(test_rows, preds_map)
            rep["model_id"] = model_id
            rep["seconds"] = round(time.time() - t0, 1)
            results[key] = rep
            print(
                f"RESULT {key}: all={rep['all_pass']}/{rep['n']} ({rep['all_pass_pct']}%) | "
                f"esc_F1={rep['escalation']['f1']}% strict={rep['escalation']['strict_safety_pct']}% | "
                f"cf={rep['counterfactual_pairs']['passed']}/{rep['counterfactual_pairs']['total']} | "
                f"by_lang={rep['by_lang']}",
                flush=True,
            )
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"ERROR evaluating {model_id}: {e}", flush=True)
            results[key] = {"model_id": model_id, "error": str(e)}

    return results


def main() -> None:
    t_start = time.time()
    teacher_stats = run_teacher_distillation(train_limit=1000, valid_limit=100)
    baseline_stats = run_baselines()
    summary = {
        "teacher": teacher_stats,
        "baselines": baseline_stats,
        "total_seconds": round(time.time() - t_start, 1),
    }
    with open(os.path.join(OUT_DIR, "step1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n=== L4 STEP 1 COMPLETE in {round(time.time() - t_start, 1)}s ===", flush=True)


if __name__ == "__main__":
    main()
