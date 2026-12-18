#!/usr/bin/env python3
"""L4 Step 6:
1) Export winning v2.2 merged_final to GGUF (Q8_0, Q5_K_M, Q4_K_M) using prebuilt /content/llama.cpp.
2) Zero-shot baseline eval of mistralai/Ministral-3-8B-Instruct-2512-BF16 on test_frozen_v22.jsonl
   (same prompt + verifier as Step 5) + position-swapped blind judge vs v22_tuned.
"""
from __future__ import annotations

import gc
import json
import os
import random
import re
import subprocess
import sys
import time
import torch

sys.path.insert(0, "/content/v2")
from verifier import evaluate_predictions  # noqa: E402

OUT = "/content/v2/out/v22"
GGUF_DIR = os.path.join(OUT, "gguf")
PREDS = os.path.join(OUT, "preds")
MERGED = os.path.join(OUT, "merged_final")
os.makedirs(GGUF_DIR, exist_ok=True)
os.makedirs(PREDS, exist_ok=True)


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def save_jsonl(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def export_v22_gguf():
    t0 = time.time()
    print("=== 1. Export v2.2 GGUFs (Q8_0, Q5_K_M, Q4_K_M) ===", flush=True)
    bf16_path = os.path.join(GGUF_DIR, "au-frontdesk-4b-v0.2.2-bf16.gguf")
    targets = {
        "Q8_0": os.path.join(GGUF_DIR, "au-frontdesk-4b-v0.2.2-Q8_0.gguf"),
        "Q5_K_M": os.path.join(GGUF_DIR, "au-frontdesk-4b-v0.2.2-Q5_K_M.gguf"),
        "Q4_K_M": os.path.join(GGUF_DIR, "au-frontdesk-4b-v0.2.2-Q4_K_M.gguf"),
    }
    if not all(os.path.exists(p) and os.path.getsize(p) > 1_000_000_000 for p in targets.values()):
        subprocess.run(
            [
                sys.executable,
                "/content/llama.cpp/convert_hf_to_gguf.py",
                MERGED,
                "--outfile",
                bf16_path,
                "--outtype",
                "bf16",
            ],
            check=True,
        )
        for q, dst in targets.items():
            subprocess.run(
                ["/content/llama.cpp/build/bin/llama-quantize", bf16_path, dst, q],
                check=True,
            )
        if os.path.exists(bf16_path):
            os.remove(bf16_path)
    sizes = {q: round(os.path.getsize(p) / (1024**3), 2) for q, p in targets.items() if os.path.exists(p)}
    print(f"GGUF export done in {round(time.time()-t0)}s: {sizes}", flush=True)
    return {"files": targets, "gb": sizes, "seconds": round(time.time() - t0, 1)}


def eval_ministral(rows):
    t0 = time.time()
    mid = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    print(f"\n=== 2. Eval base_ministral3_8b: {mid} ===", flush=True)
    from transformers import AutoTokenizer, AutoModelForImageTextToText, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(mid)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.bfloat16, device_map="auto")
    except Exception as e:
        print(f"AutoModelForImageTextToText fallback ({e})", flush=True)
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    prompts = []
    for r in rows:
        msgs = r["messages"][:2]
        try:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            p = f"<s>[SYSTEM_PROMPT]{msgs[0]['content']}[/SYSTEM_PROMPT][INST]{msgs[1]['content']}[/INST]"
        prompts.append(p)

    outs = []
    bsz = 12
    t_gen = time.time()
    for i in range(0, len(prompts), bsz):
        batch = prompts[i : i + bsz]
        inp = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1800)
        inp = {k: v.to(model.device) for k, v in inp.items() if k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=260,
                pad_token_id=tok.pad_token_id,
                do_sample=False,
            )
        gen = tok.batch_decode(out[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)
        outs.extend([g.strip() for g in gen])
        del inp, out
        torch.cuda.empty_cache()
        if ((i // bsz) + 1) % 4 == 0 or (i + bsz) >= len(prompts):
            print(f"  gen {min(i+bsz, len(prompts))}/{len(prompts)} in {time.time()-t_gen:.0f}s", flush=True)

    preds = [{"id": r["id"], "pred": x} for r, x in zip(rows, outs)]
    save_jsonl(os.path.join(PREDS, "base_ministral3_8b.jsonl"), preds)
    rep = evaluate_predictions(rows, {d["id"]: d["pred"] for d in preds})
    print(
        f"RESULT base_ministral3_8b: all={rep['all_pass']}/{rep['n']} ({rep['all_pass_pct']}%) | "
        f"esc_F1={rep['escalation']['f1']}% strict={rep['escalation']['strict_safety_pct']}% | "
        f"cf={rep['counterfactual_pairs']['passed']}/{rep['counterfactual_pairs']['total']} | "
        f"vet={rep['per_check'].get('vet_emergency_routing')} | {round(time.time()-t0)}s",
        flush=True,
    )
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return rep, {d["id"]: d["pred"] for d in preds}


def blind_judge_vs_ministral(rows, ministral_preds):
    print("\n=== 3. Blind Judge: base_ministral3_8b vs v22_tuned (50 rows) ===", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tuned_preds = {d["id"]: d["pred"] for d in load_jsonl(os.path.join(PREDS, "v22_tuned.jsonl"))}
    rng = random.Random(20261219)
    sample = rng.sample(rows, 50)

    jid = "Qwen/Qwen3-14B-FP8"
    jtok = AutoTokenizer.from_pretrained(jid)
    jtok.padding_side = "left"
    if jtok.pad_token is None:
        jtok.pad_token = jtok.eos_token
    jmod = AutoModelForCausalLM.from_pretrained(jid, device_map="auto", dtype="auto")
    jmod.eval()

    j_sys = (
        "You are grading two front-desk customer replies (A and B) for an Australian small business.\n"
        "Prefer the reply that:\n"
        "1. Follows every COMPANY and SOP rule (escalation, phone, booking link, no invented prices/times, correct language).\n"
        "2. Sounds like a warm, natural, concise human receptionist (penalise robotic filler, unnecessary verbosity, or repeating rules).\n"
        "Reply with ONLY one token: A, B, or TIE."
    )

    prompts = []
    meta = []
    for r in sample:
        rid = r["id"]
        u = r["messages"][1]["content"]
        a_txt, b_txt = ministral_preds[rid], tuned_preds[rid]
        for swapped in (False, True):
            first, second = (b_txt, a_txt) if swapped else (a_txt, b_txt)
            umsg = f"{u}\n\n---\nREPLY A:\n{first}\n\nREPLY B:\n{second}\n\nWhich reply is better? Answer A, B, or TIE."
            msgs = [{"role": "system", "content": j_sys}, {"role": "user", "content": umsg}]
            try:
                p = jtok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p = jtok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prompts.append(p)
            meta.append((rid, swapped))

    outs = []
    for i in range(0, len(prompts), 12):
        batch = prompts[i : i + 12]
        inp = jtok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2200).to(jmod.device)
        with torch.no_grad():
            out = jmod.generate(**inp, max_new_tokens=16, pad_token_id=jtok.pad_token_id, do_sample=False)
        outs.extend([g.strip() for g in jtok.batch_decode(out[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)])
        del inp, out
        torch.cuda.empty_cache()

    def parse_vote(s, swapped):
        m = re.search(r"\b(TIE|A|B)\b", s.upper())
        tok_v = m.group(1) if m else "TIE"
        if tok_v == "TIE":
            return "tie"
        if not swapped:
            return "base" if tok_v == "A" else "tuned"
        return "tuned" if tok_v == "A" else "base"

    by_id = {}
    for (rid, swapped), raw in zip(meta, outs):
        by_id.setdefault(rid, {})["swapped" if swapped else "fwd"] = parse_vote(raw, swapped)

    tw = bw = ti = 0
    for rid, d in by_id.items():
        if d["fwd"] == d["swapped"]:
            fin = d["fwd"]
        else:
            fin = "tie"
        d["final"] = fin
        if fin == "tuned":
            tw += 1
        elif fin == "base":
            bw += 1
        else:
            ti += 1
    res = {"n": len(sample), "tuned_wins": tw, "ties": ti, "base_wins": bw, "details": by_id}
    print(f"Blind base_ministral3_8b vs v22_tuned: tuned={tw} ties={ti} base={bw}", flush=True)
    del jmod, jtok
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    t0 = time.time()
    gguf_info = export_v22_gguf()
    rows = load_jsonl(os.path.join(OUT, "test_frozen_v22.jsonl"))
    m_rep, m_preds = eval_ministral(rows)
    b_res = blind_judge_vs_ministral(rows, m_preds)
    summary = {
        "gguf": gguf_info,
        "base_ministral3_8b": m_rep,
        "blind_vs_ministral3_8b": b_res,
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT, "step6_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n=== STEP 6 DONE in {summary['seconds']}s ===", flush=True)


if __name__ == "__main__":
    main()
