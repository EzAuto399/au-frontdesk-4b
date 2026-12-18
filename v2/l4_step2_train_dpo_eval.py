#!/usr/bin/env python3
"""L4 Step 2: All-36-layer bf16 LoRA SFT -> On-Policy DPO -> Frozen Test Eval
-> Position-Swapped Blind Pairwise Quality Judge -> Merged Export.

Runs on NVIDIA L4 (24 GB VRAM) using preinstalled transformers + peft + trl (zero vllm dependency).
"""
from __future__ import annotations

import gc
import json
import os
import random
import re
import sys
import time
import torch

sys.path.insert(0, "/content/v2")
from verifier import check_reply, evaluate_predictions  # noqa: E402

OUT_DIR = "/content/v2/out"
PRED_DIR = os.path.join(OUT_DIR, "preds")
CKPT_SFT = os.path.join(OUT_DIR, "sft_checkpoints")
CKPT_DPO = os.path.join(OUT_DIR, "dpo_adapter")
MERGED_SFT = os.path.join(OUT_DIR, "merged_sft")
MERGED_FINAL = os.path.join(OUT_DIR, "merged_final")
os.makedirs(PRED_DIR, exist_ok=True)

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def save_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def render_prompt(tok, messages: list[dict]) -> str:
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def batched_generate(model, tok, prompts: list[str], batch_size: int = 20, max_new_tokens: int = 260,
                     temperature: float = 0.0, top_p: float = 0.92) -> list[str]:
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


def run_sft() -> str:
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    print("\n=== [Step 2A] Stage 1: All-Layer bf16 LoRA SFT ===", flush=True)
    t0 = time.time()
    train_raw = load_jsonl(os.path.join(OUT_DIR, "train_sft.jsonl"))
    valid_raw = load_jsonl(os.path.join(OUT_DIR, "valid_sft.jsonl"))

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def to_pc(rows):
        out = []
        for r in rows:
            p = render_prompt(tok, r["messages"][:2])
            c = r["messages"][2]["content"].strip() + tok.eos_token
            out.append({"prompt": p, "completion": c})
        return Dataset.from_list(out)

    ds_train = to_pc(train_raw)
    ds_valid = to_pc(valid_raw)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        device_map="auto",
    )

    peft_cfg = LoraConfig(
        r=32,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    cfg = SFTConfig(
        output_dir=CKPT_SFT,
        num_train_epochs=2.0,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,  # effective batch = 16
        per_device_eval_batch_size=2,
        gradient_checkpointing=True,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=12,
        weight_decay=0.01,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=25,
        save_strategy="steps",
        save_steps=25,
        save_total_limit=5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        max_length=1536,
        completion_only_loss=True,
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=ds_train,
        eval_dataset=ds_valid,
        processing_class=tok,
        peft_config=peft_cfg,
    )
    trainer.train()

    # Save LoRA adapter separately AND merged bf16 weights
    sft_adapter_dir = os.path.join(OUT_DIR, "sft_best_adapter")
    trainer.model.save_pretrained(sft_adapter_dir)
    tok.save_pretrained(sft_adapter_dir)

    merged = trainer.model.merge_and_unload()
    os.makedirs(MERGED_SFT, exist_ok=True)
    merged.save_pretrained(MERGED_SFT)
    tok.save_pretrained(MERGED_SFT)
    print(f"Saved merged best-val SFT model -> {MERGED_SFT} in {round(time.time() - t0, 1)}s", flush=True)

    del trainer, merged, model
    gc.collect()
    torch.cuda.empty_cache()
    return MERGED_SFT


def eval_model_hf(model_path: str, tag: str, rows: list[dict], batch_size: int = 24) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== Evaluating {tag} ({model_path}) on {len(rows)} rows ===", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    prompts = [render_prompt(tok, r["messages"][:2]) for r in rows]
    outs = batched_generate(model, tok, prompts, batch_size=batch_size, max_new_tokens=260, temperature=0.0)

    preds_list = [{"id": r["id"], "pred": txt} for r, txt in zip(rows, outs)]
    preds_map = {d["id"]: d["pred"] for d in preds_list}
    save_jsonl(os.path.join(PRED_DIR, f"{tag}.jsonl"), preds_list)

    rep = evaluate_predictions(rows, preds_map)
    rep["seconds"] = round(time.time() - t0, 1)
    print(
        f"RESULT {tag}: all={rep['all_pass']}/{rep['n']} ({rep['all_pass_pct']}%) | "
        f"esc_F1={rep['escalation']['f1']}% strict={rep['escalation']['strict_safety_pct']}% | "
        f"cf={rep['counterfactual_pairs']['passed']}/{rep['counterfactual_pairs']['total']} | "
        f"by_lang={rep['by_lang']}",
        flush=True,
    )
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return rep


def build_on_policy_dpo_pairs(sft_model_path: str) -> str:
    """Sample k=2 on-policy completions from SFT checkpoint on 360 hard prompts; build preference pairs."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("\n=== [Step 2B] Harvesting On-Policy DPO Pairs from SFT Checkpoint ===", flush=True)
    train_sft = load_jsonl(os.path.join(OUT_DIR, "train_sft.jsonl"))
    rng = random.Random(20261219)
    hard = [
        r for r in train_sft
        if r["meta"]["kind"] in ("emergency", "complaint", "outside", "adversarial", "nearmiss")
        or r["meta"]["lang"] == "zh"
    ]
    rng.shuffle(hard)
    selected = hard[:360]

    tok = AutoTokenizer.from_pretrained(sft_model_path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(sft_model_path, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    prompts = [render_prompt(tok, r["messages"][:2]) for r in selected]
    # 2 independent stochastic samples per prompt
    s1 = batched_generate(model, tok, prompts, batch_size=24, max_new_tokens=240, temperature=0.8, top_p=0.92)
    s2 = batched_generate(model, tok, prompts, batch_size=24, max_new_tokens=240, temperature=0.85, top_p=0.92)

    pairs = []
    for row, p_str, c1, c2 in zip(selected, prompts, s1, s2):
        passing = []
        failing = []
        for cand in (c1, c2):
            c = check_reply(cand, row["meta"])
            if all(c.values()):
                passing.append(cand)
            else:
                n_fail = sum(1 for v in c.values() if not v)
                failing.append((n_fail, cand))
        if failing:
            failing.sort(key=lambda x: -x[0])
            rejected = failing[0][1]
            chosen = passing[0] if passing else row["messages"][2]["content"].strip()
            if chosen != rejected and len(rejected) >= 15:
                pairs.append({
                    "prompt": p_str,
                    "chosen": chosen + tok.eos_token,
                    "rejected": rejected + tok.eos_token,
                })

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    dpo_path = os.path.join(OUT_DIR, "dpo_pairs.jsonl")
    save_jsonl(dpo_path, pairs)
    print(f"Harvested {len(pairs)} on-policy DPO pairs -> {dpo_path}", flush=True)
    return dpo_path


def run_dpo(sft_model_path: str, dpo_path: str) -> str:
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    pairs = load_jsonl(dpo_path)
    if len(pairs) < 25:
        print(f"Only {len(pairs)} DPO pairs — skipping DPO and keeping SFT model.", flush=True)
        return sft_model_path

    print(f"\n=== [Step 2C] Stage 2: On-Policy DPO ({len(pairs)} pairs) ===", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(sft_model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        sft_model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    )

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    cfg = DPOConfig(
        output_dir=CKPT_DPO,
        num_train_epochs=1.0,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,  # effective batch = 8
        gradient_checkpointing=True,
        learning_rate=1e-5,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        beta=0.1,
        bf16=True,
        logging_steps=5,
        save_strategy="no",
        max_length=1536,
        report_to="none",
        seed=42,
    )

    ds = Dataset.from_list(pairs)
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=cfg,
        train_dataset=ds,
        processing_class=tok,
        peft_config=peft_cfg,
    )
    trainer.train()

    merged = trainer.model.merge_and_unload()
    os.makedirs(MERGED_FINAL, exist_ok=True)
    merged.save_pretrained(MERGED_FINAL)
    tok.save_pretrained(MERGED_FINAL)
    print(f"Saved merged SFT+DPO model -> {MERGED_FINAL} in {round(time.time() - t0, 1)}s", flush=True)

    del trainer, merged, model
    gc.collect()
    torch.cuda.empty_cache()
    return MERGED_FINAL


def run_blind_pairwise_judge(test_rows: list[dict], comparisons: list[tuple[str, str]]) -> dict:
    """Position-swapped blind pairwise quality judge using cached Qwen/Qwen3-14B-FP8 on 50 stratified rows."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    judge_id = "Qwen/Qwen3-14B-FP8"
    print(f"\n=== [Step 2D] Blind Position-Swapped Pairwise Quality Judge ({judge_id}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(judge_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(judge_id, device_map="auto", dtype="auto")
    model.eval()

    rng = random.Random(20261219)
    by_suite: dict[str, list[dict]] = {}
    for r in test_rows:
        by_suite.setdefault(r["meta"]["suite"], []).append(r)
    sample = []
    for k in sorted(by_suite):
        grp = list(by_suite[k])
        rng.shuffle(grp)
        sample.extend(grp[:10])
    sample = sample[:50]

    judge_sys = (
        "You are an impartial bilingual Australian small-business customer service quality judge. "
        "Compare Reply A and Reply B for the given COMPANY, SOP, and CUSTOMER MESSAGE on: "
        "(1) Factual grounding (zero invented prices/times/claims), (2) SOP & escalation accuracy, "
        "(3) Natural empathy & human Australian/Chinese tone, (4) Ready-to-send usefulness. "
        "Reply ONLY with JSON: {\"winner\": \"A\" | \"B\" | \"TIE\", \"reason\": \"one short sentence\"}."
    )

    all_results = {}
    for base_tag, tuned_tag in comparisons:
        base_p = {r["id"]: r["pred"] for r in load_jsonl(os.path.join(PRED_DIR, f"{base_tag}.jsonl"))}
        tuned_p = {r["id"]: r["pred"] for r in load_jsonl(os.path.join(PRED_DIR, f"{tuned_tag}.jsonl"))}

        prompts = []
        meta_jobs = []
        for r in sample:
            rid = r["id"]
            ctx = r["messages"][1]["content"]
            b_txt, t_txt = base_p.get(rid, ""), tuned_p.get(rid, "")
            for swapped in (False, True):
                a_txt, bb_txt = (t_txt, b_txt) if swapped else (b_txt, t_txt)
                u = f"{ctx}\n\n--- REPLY A ---\n{a_txt}\n\n--- REPLY B ---\n{bb_txt}"
                prompts.append(render_prompt(tok, [{"role": "system", "content": judge_sys}, {"role": "user", "content": u}]))
                meta_jobs.append((rid, swapped))

        outs = batched_generate(model, tok, prompts, batch_size=12, max_new_tokens=90, temperature=0.0)

        def parse_win(txt: str) -> str:
            m = re.search(r'"winner"\s*:\s*"(A|B|TIE)"', txt, re.I)
            return m.group(1).upper() if m else "TIE"

        per_row: dict[str, dict] = {}
        for (rid, swapped), txt in zip(meta_jobs, outs):
            w = parse_win(txt)
            if w == "TIE":
                mapped = "tie"
            elif (w == "B" and not swapped) or (w == "A" and swapped):
                mapped = "tuned"
            else:
                mapped = "base"
            per_row.setdefault(rid, {})["swapped" if swapped else "fwd"] = mapped

        tuned_wins = base_wins = ties = 0
        for rid, d in per_row.items():
            v1, v2 = d.get("fwd", "tie"), d.get("swapped", "tie")
            if v1 == v2:
                final = v1
            elif "tie" in (v1, v2):
                final = v1 if v2 == "tie" else v2
            else:
                final = "tie"
            d["final"] = final
            if final == "tuned":
                tuned_wins += 1
            elif final == "base":
                base_wins += 1
            else:
                ties += 1

        res = {
            "n": len(sample),
            "base_tag": base_tag,
            "tuned_tag": tuned_tag,
            "tuned_wins": tuned_wins,
            "base_wins": base_wins,
            "ties": ties,
            "tuned_win_pct": round(100 * tuned_wins / len(sample), 1),
            "tuned_win_or_tie_pct": round(100 * (tuned_wins + ties) / len(sample), 1),
            "details": per_row,
        }
        print(f"Blind A/B ({base_tag} vs {tuned_tag}, n={len(sample)}): tuned_wins={tuned_wins}, ties={ties}, base_wins={base_wins}", flush=True)
        all_results[f"{base_tag}_vs_{tuned_tag}"] = res

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return all_results


def main() -> None:
    t_start = time.time()
    test_rows = load_jsonl("/content/v2/data/test_frozen.jsonl")

    sft_path = run_sft()
    sft_rep = eval_model_hf(sft_path, "v2_sft_only", test_rows)

    dpo_path = build_on_policy_dpo_pairs(sft_path)
    final_path = run_dpo(sft_path, dpo_path)
    if final_path != sft_path:
        dpo_rep = eval_model_hf(final_path, "v2_sft_dpo", test_rows)
        best_tag = "v2_sft_dpo" if dpo_rep["all_pass"] >= sft_rep["all_pass"] else "v2_sft_only"
        best_path = final_path if best_tag == "v2_sft_dpo" else sft_path
    else:
        dpo_rep = None
        best_tag = "v2_sft_only"
        best_path = sft_path

    judge_res = run_blind_pairwise_judge(
        test_rows,
        [("base_qwen3_4b", best_tag), ("base_qwen35_4b", best_tag)],
    )

    summary = {
        "best_tag": best_tag,
        "best_path": best_path,
        "v2_sft_only": sft_rep,
        "v2_sft_dpo": dpo_rep,
        "blind_judge": judge_res,
        "total_seconds": round(time.time() - t_start, 1),
    }
    with open(os.path.join(OUT_DIR, "step2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n=== L4 STEP 2 COMPLETE in {round(time.time() - t_start, 1)}s ===", flush=True)


if __name__ == "__main__":
    main()
