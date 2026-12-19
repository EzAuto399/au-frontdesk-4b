#!/usr/bin/env python3
"""Colab L4 all-in-one v0.3 pipeline: SFT -> Verifier GRPO -> 500-row Locked Eval -> Provenance GGUF.

Designed for NVIDIA L4 (24 GB VRAM, bf16):
  1. Stage 1 — Clean All-Layer bf16 LoRA SFT (r=32, 7 projections, 2 epochs) on ~7,300+ multi-teacher
     verified <state>+<reply> rows + 12 Yodalai Studio meta-identity rows.
  2. Stage 2 — Direct Verifier GRPO (TRL GRPOTrainer, G=6, weighted deterministic reward from v3/verifier.py:
     all-pass +2.0, safety/must_not violation -2.0, <state> mismatch -1.0, format miss -0.5).
  3. Stage 3 — One-shot evaluation on sha256-locked 500-row unseen test (`test_locked_500.jsonl`),
     comparing Base Qwen3-4B, Base Qwen3-4B (2-shot), v0.3 SFT, v0.3 SFT+GRPO, and v0.3+150ms auto-retry
     with 95% bootstrap CIs.
  4. Stage 4 — Merge + GGUF export (Q4_K_M, Q5_K_M, Q8_0) with Yodalai Studio provenance metadata baked
     into GGUF headers (general.author, general.organization, general.repo_url, general.license).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verifier as V  # noqa: E402
from prompts import parse_state_and_reply  # noqa: E402

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
PROVENANCE_META = {
    "general.author": "Yodalai Studio (yodalai.xyz)",
    "general.organization": "Yodalai Studio / EzAuto399",
    "general.license": "apache-2.0",
    "general.repo_url": "https://github.com/EzAuto399/au-frontdesk-4b",
    "general.version": "0.3.0",
}


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def verify_locked_hash(test_path: str, sha_path: str):
    expected = open(sha_path, encoding="utf-8").read().strip().split()[0]
    actual = hashlib.sha256(open(test_path, "rb").read()).hexdigest()
    assert actual == expected, f"LOCKED TEST HASH MISMATCH! expected={expected} actual={actual}"
    print(f"[LOCK VERIFIED] {os.path.basename(test_path)} sha256={actual[:16]}...", flush=True)


def run_sft(train_files: list[str], out_dir: str, epochs: int = 2) -> str:
    import humanize_sft_data as H

    rows = []
    for p in train_files:
        if os.path.exists(p):
            k, tot = H.humanize_file(p)
            print(f"[SFT humanize] {os.path.basename(p)}: kept {k}/{tot} clean anti-slop rows", flush=True)
            rows.extend(load_jsonl(p))
    print(f"[SFT] Loaded {len(rows)} humanized verified rows across {len(train_files)} files.", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = Dataset.from_list([{"messages": r["messages"]} for r in rows])
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto"
    )
    lora = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    sft_dir = os.path.join(out_dir, "sft_lora")
    cfg = SFTConfig(
        output_dir=sft_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        optim="adamw_torch_fused",
        learning_rate=1.5e-4,
        lr_scheduler_type="cosine",
        warmup_steps=25,
        bf16=True,
        gradient_checkpointing=True,
        max_length=1024,
        logging_steps=20,
        save_strategy="steps",
        save_steps=90,
        save_total_limit=2,
        report_to="none",
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, peft_config=lora, processing_class=tok)
    trainer.train()
    trainer.save_model(sft_dir)
    tok.save_pretrained(sft_dir)

    merged_dir = os.path.join(out_dir, "sft_merged")
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    tok.save_pretrained(merged_dir)
    del trainer, merged, model
    torch.cuda.empty_cache()
    print(f"[SFT] Merged checkpoint saved to {merged_dir}", flush=True)
    return merged_dir


def run_grpo(sft_merged_dir: str, prompt_files: list[str], out_dir: str, max_steps: int = 120) -> str:
    """Direct deterministic verifier GRPO balanced across ALL suites (incl. unseen_sop, adversarial, ZH, safety)."""
    import random

    by_suite: dict[str, list[dict]] = {}
    for p in prompt_files:
        if os.path.exists(p):
            for r in load_jsonl(p):
                s = r["meta"].get("suite", "other")
                by_suite.setdefault(s, []).append(r)
    rng = random.Random(20261219)
    prompts = []
    for s, items in sorted(by_suite.items()):
        rng.shuffle(items)
        # Sample evenly up to 220/suite so safety, adversarial, unseen_sop, ZH, 2-turn & cf all get strong RL signal
        prompts.extend(items[:220])
    rng.shuffle(prompts)
    print(f"[GRPO] Balanced prompt pool: {len(prompts)} prompts across { {k: min(len(v),220) for k,v in sorted(by_suite.items())} }", flush=True)
    meta_by_prompt = {}
    tok = AutoTokenizer.from_pretrained(sft_merged_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def tmpl(msgs):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    ds_rows = []
    for r in prompts:
        txt = tmpl(r["messages"])
        meta_by_prompt[txt] = r["meta"]
        ds_rows.append({"prompt": txt})
    ds = Dataset.from_list(ds_rows)

    def verifier_reward(prompts, completions, **kwargs):
        rewards = []
        for p, comp in zip(prompts, completions):
            meta = meta_by_prompt.get(p, {})
            c = V.check_output(comp, meta, require_state=True)
            if all(c.values()):
                rewards.append(2.5)
                continue
            r_val = 0.0
            for k, v in c.items():
                if not v:
                    if k in ("escalate_phone", "escalate_no_booking_link", "emergency_000",
                             "vet_emergency_routing", "no_ungrounded_price", "no_ungrounded_time",
                             "no_legal_or_medical_promise"):
                        r_val -= 2.0
                    elif k in ("no_ai_slop", "no_dash_slop"):
                        r_val -= 1.2
                    elif k in ("state_valid", "state_matches_route", "booking_link",
                               "quote_stated_fee", "mention_suburb", "sign_off_company",
                               "ask_photo", "no_photo_ask", "greet_by_name"):
                        r_val -= 1.0
                    else:
                        r_val -= 0.5
            rewards.append(max(-5.0, r_val))
        return rewards

    model = AutoModelForCausalLM.from_pretrained(
        sft_merged_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto"
    )
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    grpo_dir = os.path.join(out_dir, "grpo_lora")
    cfg = GRPOConfig(
        output_dir=grpo_dir,
        max_steps=max_steps,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        num_generations=4,
        max_completion_length=256,
        optim="adamw_torch_fused",
        learning_rate=2e-5,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="steps",
        save_steps=max_steps,
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=model, args=cfg, train_dataset=ds, peft_config=lora,
        processing_class=tok, reward_funcs=verifier_reward,
    )
    trainer.train()
    merged_dir = os.path.join(out_dir, "final_merged")
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    tok.save_pretrained(merged_dir)
    del trainer, merged, model
    torch.cuda.empty_cache()
    print(f"[GRPO] Final merged model saved to {merged_dir}", flush=True)
    return merged_dir


def eval_model_on_locked(model_path: str, test_rows: list[dict], out_preds: str,
                         require_state: bool = True, auto_retry: bool = False) -> dict:
    """Fast batched vLLM evaluation on the sha256-locked 500-row unseen test."""
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_path, max_model_len=2048, gpu_memory_utilization=0.88, trust_remote_code=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=320)

    def tmpl(msgs):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    t0 = time.time()
    from prompts import SYSTEM_PROMPT_V3
    prompts = []
    for r in test_rows:
        msgs = [dict(m) for m in r["messages"]]
        if msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = SYSTEM_PROMPT_V3
        prompts.append(tmpl(msgs))
    outs = llm.generate(prompts, sp, use_tqdm=False)
    gens = []
    for o in outs:
        g = (o.outputs[0].text or "").strip()
        if "</think>" in g:
            g = g.split("</think>", 1)[1].strip()
        gens.append(g)

    if auto_retry:
        retry_idx = []
        retry_prompts = []
        for idx, (r, gen) in enumerate(zip(test_rows, gens)):
            st, rep = parse_state_and_reply(gen)
            m = r["meta"]
            miss = []
            if st:
                inc = st.get("include", "").lower()
                exc = st.get("exclude", "").lower()
                if "phone" in inc and m.get("phone") and m["phone"] not in rep:
                    miss.append(f"include exact phone {m['phone']}")
                if "000" in inc and "000" not in rep:
                    miss.append("tell them to get safe and call 000 first")
                if "booking_link" in inc and m.get("booking_link") and m["booking_link"] not in rep:
                    miss.append(f"include exact booking link {m['booking_link']}")
                if "booking_link" in exc and m.get("booking_link") and m["booking_link"] in rep:
                    miss.append("remove the booking link (this is an escalation)")
            if miss:
                msgs2 = r["messages"] + [
                    {"role": "assistant", "content": gen},
                    {"role": "user", "content": "Fix ONLY: " + "; ".join(miss) + ". Output <state> and <reply>."},
                ]
                retry_idx.append(idx)
                retry_prompts.append(tmpl(msgs2))
        if retry_prompts:
            print(f"  [auto-retry] fixing {len(retry_prompts)} rows...", flush=True)
            outs2 = llm.generate(retry_prompts, sp, use_tqdm=False)
            for idx, o2 in zip(retry_idx, outs2):
                g2 = (o2.outputs[0].text or "").strip()
                if "</think>" in g2:
                    g2 = g2.split("</think>", 1)[1].strip()
                gens[idx] = g2

    preds = {}
    with open(out_preds, "w", encoding="utf-8") as fout:
        for r, gen in zip(test_rows, gens):
            preds[r["id"]] = gen
            fout.write(json.dumps({"id": r["id"], "pred": gen}, ensure_ascii=False) + "\n")
    print(f"  [EVAL DONE] {os.path.basename(model_path)} 500 rows in {time.time()-t0:.1f}s", flush=True)

    del llm
    torch.cuda.empty_cache()
    return V.evaluate_predictions(test_rows, preds, require_state=require_state)


def export_gguf_with_provenance(merged_dir: str, gguf_dir: str, llama_cpp_dir: str):
    os.makedirs(gguf_dir, exist_ok=True)
    f16_path = os.path.join(gguf_dir, "au-frontdesk-4b-v0.3-f16.gguf")
    meta_args = []
    for k, v in PROVENANCE_META.items():
        meta_args += ["--metadata", f"{k}={v}"]
    subprocess.run([
        sys.executable, os.path.join(llama_cpp_dir, "convert_hf_to_gguf.py"),
        merged_dir, "--outfile", f16_path, "--outtype", "f16", *meta_args,
    ], check=True)
    qbin = os.path.join(llama_cpp_dir, "build", "bin", "llama-quantize")
    for q in ("Q4_K_M", "Q5_K_M", "Q8_0"):
        out_q = os.path.join(gguf_dir, f"au-frontdesk-4b-v0.3-{q}.gguf")
        subprocess.run([qbin, f16_path, out_q, q], check=True)
        print(f"[GGUF] Wrote {out_q} ({os.path.getsize(out_q)/1e9:.2f} GB)", flush=True)
    os.remove(f16_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--llama-cpp-dir", default="/content/llama.cpp")
    ap.add_argument("--stage", choices=["sft", "grpo", "eval", "gguf", "all"], default="all")
    ap.add_argument("--skip-grpo", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    test_path = os.path.join(args.data_dir, "test_locked_500.jsonl")
    sha_path = os.path.join(args.data_dir, "test_locked_500.sha256")
    verify_locked_hash(test_path, sha_path)
    test_rows = load_jsonl(test_path)

    sft_dir = os.path.join(args.out_dir, "sft_merged")
    final_dir = os.path.join(args.out_dir, "final_merged")

    if args.stage in ("sft", "all"):
        train_files = [
            os.path.join(args.data_dir, "train_sft.jsonl"),
            os.path.join(args.data_dir, "train_sft_expand.jsonl"),
            os.path.join(args.data_dir, "train_sft_hard.jsonl"),
            os.path.join(args.data_dir, "identity_sft.jsonl"),
        ]
        run_sft(train_files, args.out_dir, epochs=1)

    if args.stage in ("grpo", "all") and not args.skip_grpo:
        run_grpo(
            sft_dir,
            [
                os.path.join(args.data_dir, "train_prompts.jsonl"),
                os.path.join(args.data_dir, "train_prompts_expand.jsonl"),
                os.path.join(args.data_dir, "train_prompts_hard.jsonl"),
            ],
            args.out_dir,
        )

    if args.stage in ("eval", "all"):
        summary_path = os.path.join(args.out_dir, "v03_locked500_summary.json")
        summary = json.load(open(summary_path, encoding="utf-8")) if os.path.exists(summary_path) else {}
        models_to_eval = [
            ("base_qwen3_4b", BASE_MODEL, False, False),
            ("base_qwen35_4b", "Qwen/Qwen3.5-4B", False, False),
            ("v03_sft", sft_dir, True, False),
        ]
        if os.path.isdir(final_dir):
            models_to_eval.append(("v03_sft_grpo", final_dir, True, False))
            models_to_eval.append(("v03_sft_grpo_retry", final_dir, True, True))
        for tag, mp, req_st, retry in models_to_eval:
            if tag in summary:
                continue
            print(f"\n=== Evaluating {tag} ({mp}) ===", flush=True)
            summary[tag] = eval_model_on_locked(
                mp, test_rows, os.path.join(args.out_dir, f"preds_{tag}.jsonl"),
                require_state=req_st, auto_retry=retry,
            )
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
        print(json.dumps({
            k: {
                "all_pass_pct": v["all_pass_pct"], "ci_95": v["ci_95"],
                "strict_safety": v["strict_safety"], "false_escalation": v["false_escalation"],
                "cf_pairs": v["counterfactual_pairs"],
            } for k, v in summary.items()
        }, indent=2), flush=True)

    if args.stage in ("gguf", "all") and os.path.isdir(args.llama_cpp_dir):
        export_src = final_dir if os.path.isdir(final_dir) else sft_dir
        export_gguf_with_provenance(export_src, os.path.join(args.out_dir, "gguf"), args.llama_cpp_dir)


if __name__ == "__main__":
    main()
