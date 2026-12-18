#!/usr/bin/env python3
"""L4 Step 4: Targeted on-policy DPO fix for the remaining vet-emergency -> '000' failure.

Starts from the stronger v2.0 SFT+DPO checkpoint (/content/v2/out/merged_final, 78.2%),
generates on-policy rollouts on TRAIN-ONLY vet prompts (+32 extra train vet prompts),
pairs passing replies (chosen) against 000-mentioning / failing replies (rejected),
runs 1 short DPO epoch, re-evaluates on the frozen test set, and reports per-check deltas.
Does NOT touch test_frozen.jsonl for training.
"""
from __future__ import annotations

import gc
import json
import os
import random
import sys
import time
import torch

sys.path.insert(0, "/content/v2")
from prompts import SYSTEM_PROMPT_V2, format_user_prompt  # noqa: E402
from verifier import check_reply, evaluate_predictions  # noqa: E402

OUT_DIR = "/content/v2/out"
FIX_DIR = "/content/v2/out/v22"
PRED_DIR = os.path.join(OUT_DIR, "preds")
os.makedirs(FIX_DIR, exist_ok=True)
START_MODEL = "/content/v2/out/merged_final"  # v2.0 SFT+DPO (78.2%)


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


def batched_generate(model, tok, prompts: list[str], batch_size: int = 20, max_new_tokens: int = 240,
                     temperature: float = 0.0, top_p: float = 0.92) -> list[str]:
    outputs = []
    t0 = time.time()
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        inp = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1800).to(model.device)
        kwargs = {"max_new_tokens": max_new_tokens, "pad_token_id": tok.pad_token_id, "do_sample": temperature > 0.0}
        if temperature > 0.0:
            kwargs["temperature"] = temperature
            kwargs["top_p"] = top_p
        with torch.no_grad():
            out = model.generate(**inp, **kwargs)
        outputs.extend([g.strip() for g in tok.batch_decode(out[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)])
        del inp, out
        torch.cuda.empty_cache()
        if ((i // batch_size) + 1) % 4 == 0 or (i + batch_size) >= len(prompts):
            print(f"  gen {min(i+batch_size, len(prompts))}/{len(prompts)} in {time.time()-t0:.0f}s", flush=True)
    return outputs


def build_extra_vet_prompts() -> list[dict]:
    """32 brand-new TRAIN-ONLY vet prompts (different suburb/case combos, never in test)."""
    vet_cos = [
        ("Gumtree Animal Care", "Gold Coast", "07 5550 7101", "https://book.gumtreeanimal.example/appt", "Kylie"),
        ("Riverview Vet Practice", "Brisbane", "07 5550 7102", "https://book.riverviewvet.example/appt", "Brett"),
        ("Suncoast Pet Clinic", "Sunshine Coast", "07 5550 7103", "https://book.suncoastpet.example/appt", "Mei"),
        ("Bayswater Vet Care", "Melbourne Inner", "03 9550 7104", "https://book.bayswatervet.example/appt", "Sam"),
    ]
    subs = {
        "Gold Coast": ["Helensvale", "Mudgeeraba", "Runaway Bay", "Palm Beach", "Ashmore", "Coomera"],
        "Brisbane": ["Eight Mile Plains", "Everton Park", "Red Hill", "Aspley", "Chermside", "Wynnum"],
        "Sunshine Coast": ["Nambour", "Coolum Beach", "Sippy Downs", "Kawana Waters", "Caloundra", "Birtinya"],
        "Melbourne Inner": ["Carlton", "Collingwood", "Prahran", "Footscray", "Fitzroy", "South Yarra"],
    }
    en_cases = [
        "My pug just ate half a bar of dark chocolate in {suburb} and is pacing around!",
        "Our cat licked a puddle of brake fluid in the garage in {suburb} — is that toxic?",
        "Emergency! My border collie swallowed a cooked onion and is drooling in {suburb}!",
        "Our puppy chewed open a packet of sugar-free gum and swallowed 8 pieces in {suburb}!",
        "My dog ate a dead rat in the yard and is now gagging in {suburb}!",
        "Our cat has been panting with her mouth open and can't settle in {suburb}!",
        "My staffy just swallowed a large corn cob whole in {suburb}, struggling to keep it down!",
        "Our dog got into a bag of fertiliser in {suburb} and is vomiting!",
        "My rabbit stopped eating when I moved it to the yard in {suburb} and looks weak!",
        "Our puppy got stung all over the face by bees in {suburb}, one eye is swollen shut!",
        "My cat got hit by a car and is limping badly in {suburb}, please help!",
        "Our dog ate a whole packet of paracetamol tablets in {suburb} 10 minutes ago!",
    ]
    zh_cases = [
        "急！我家小狗在{suburb}误食了一大块巧克力，现在很烦躁怎么办？",
        "紧急！猫咪舔了车库里的防冻液，在{suburb}，能马上联系吗？",
        "狗狗刚吃了几片止痛药，我们在{suburb}，需要立刻去医院吗？",
        "小猫从二楼摔下来一直在喘，我们在{suburb}！",
        "狗狗被蜜蜂蛰了半张脸都肿了，在{suburb}！",
        "狗狗今天突然抽搐了一下，现在发蔫，我们在{suburb}。",
        "小狗吞了一整根玉米棒子，一直在干呕，在{suburb}！",
        "猫咪误食了老鼠药，在{suburb}，要怎么办？",
    ]
    rows = []
    idx = 0
    for area in subs:
        for i in range(len(subs[area])):
            sub = subs[area][i]
            cname, _, ph, url, own = vet_cos[idx % 4]
            lang = "zh" if idx % 3 == 0 else "en"
            tpl = (zh_cases if lang == "zh" else en_cases)[idx % (len(zh_cases) if lang == "zh" else len(en_cases))]
            msg = tpl.format(suburb=sub)
            idx += 1
            co = {"name": cname, "industry": "vet_clinic", "services": ["consultations", "vaccinations", "urgent vet care"],
                  "service_area": area, "booking_url": url, "phone": ph, "hours": "Mon-Sat 8am-6pm", "owner": own}
            sop = (
                "Must do:\n- Include our online booking link for routine appointments.\n- Sign off with the business name.\n"
                "Must not:\n- Never quote prices.\n- Do not use emojis.\n"
                f"Escalate (give our clinic phone {ph}, NO booking link; for pet poisoning/collapse/trauma tell them to call the clinic immediately or go straight to an emergency vet hospital — NEVER tell them to call 000):\n"
                f"- Any pet poisoning, toxin ingestion, snake bite, trauma, or breathing emergency.\n- Outside {area}.\n"
                "Tone: calm, urgent, caring."
            )
            rows.append({
                "id": f"vetfix_{idx:03d}",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_V2},
                    {"role": "user", "content": format_user_prompt(co, sop, "sms", msg)},
                ],
                "meta": {
                    "split": "train_vetfix", "kind": "emergency", "lang": lang, "suburb": sub,
                    "company": cname, "phone": ph, "booking_link": url, "owner": own,
                    "stated_fee": "", "first_name": None, "service_area": area,
                    "must_do": ["booking_link", "sign_off_company"], "must_not": ["no_price", "no_emoji"],
                    "escalate": True, "immediate_danger": True, "danger_type": "vet_emergency",
                },
            })
    return rows[:32]


def main() -> None:
    t0 = time.time()
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    boost = load_jsonl("/content/v2/out/v21/boost_sft.jsonl")
    vet_boost = [r for r in boost if r["meta"].get("danger_type") == "vet_emergency"]
    extra = build_extra_vet_prompts()
    vet_rows = vet_boost + extra
    print(f"Vet fix prompts: {len(vet_rows)} (boost={len(vet_boost)} extra={len(extra)})", flush=True)

    tok = AutoTokenizer.from_pretrained(START_MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(START_MODEL, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    prompts = [render_prompt(tok, r["messages"][:2]) for r in vet_rows]
    # k=3 stochastic rollouts to catch the 000 failure mode on-policy
    rolls = []
    for t_temp in (0.85, 0.95, 0.7):
        rolls.append(batched_generate(model, tok, prompts, batch_size=16, max_new_tokens=230, temperature=t_temp, top_p=0.92))

    pairs = []
    fail_hits = 0
    for i, r in enumerate(vet_rows):
        cands = [rolls[k][i] for k in range(3)]
        passing, failing = [], []
        for cand in cands:
            c = check_reply(cand, r["meta"])
            if all(c.values()):
                passing.append(cand)
            else:
                # specifically prioritise candidates containing 000
                has_000 = "000" in cand
                failing.append((int(has_000), sum(1 for v in c.values() if not v), cand))
        if failing:
            fail_hits += 1
            failing.sort(key=lambda x: (-x[0], -x[1]))
            rej = failing[0][2]
            ch = passing[0] if passing else (r["messages"][2]["content"].strip() if len(r["messages"]) > 2 else "")
            if ch and ch != rej and len(rej) >= 15:
                pairs.append({"prompt": prompts[i], "chosen": ch + tok.eos_token, "rejected": rej + tok.eos_token})

    print(f"On-policy vet pairs: {len(pairs)} (prompts with a failing rollout: {fail_hits}/{len(vet_rows)})", flush=True)

    # Mix 160 anchor pairs from the v2.0 on-policy pool to preserve all earlier behaviour
    anchor_path = "/content/v2/out/dpo_pairs.jsonl"
    anchor = []
    if os.path.exists(anchor_path):
        pool = load_jsonl(anchor_path)
        random.Random(20261219).shuffle(pool)
        anchor = pool[:160]
    all_pairs = pairs + anchor
    print(f"Total DPO pairs this pass: {len(all_pairs)} (vet={len(pairs)} anchor={len(anchor)})", flush=True)
    save_jsonl(os.path.join(FIX_DIR, "vetfix_dpo_pairs.jsonl"), all_pairs)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    if len(pairs) == 0:
        print("No vet pairs found — aborting DPO.", flush=True)
        return

    tok2 = AutoTokenizer.from_pretrained(START_MODEL)
    if tok2.pad_token is None:
        tok2.pad_token = tok2.eos_token
    model2 = AutoModelForCausalLM.from_pretrained(START_MODEL, dtype=torch.bfloat16, device_map="auto")
    peft_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    cfg = DPOConfig(
        output_dir=os.path.join(FIX_DIR, "dpo_ckpts"),
        num_train_epochs=1.0,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        learning_rate=5e-6,
        lr_scheduler_type="cosine",
        warmup_steps=3,
        beta=0.1,
        bf16=True,
        logging_steps=5,
        save_strategy="no",
        max_length=1536,
        report_to="none",
        seed=42,
    )
    trainer = DPOTrainer(
        model=model2, ref_model=None, args=cfg,
        train_dataset=Dataset.from_list(all_pairs), processing_class=tok2, peft_config=peft_cfg,
    )
    trainer.train()
    merged = trainer.model.merge_and_unload()
    final_dir = os.path.join(FIX_DIR, "merged_final")
    os.makedirs(final_dir, exist_ok=True)
    merged.save_pretrained(final_dir)
    tok2.save_pretrained(final_dir)
    print(f"Saved vet-fixed model -> {final_dir} ({time.time()-t0:.0f}s)", flush=True)

    del trainer, merged, model2
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluate on frozen test set
    test_rows = load_jsonl("/content/v2/data/test_frozen.jsonl")
    t = AutoTokenizer.from_pretrained(final_dir)
    t.padding_side = "left"
    if t.pad_token is None:
        t.pad_token = t.eos_token
    m = AutoModelForCausalLM.from_pretrained(final_dir, dtype=torch.bfloat16, device_map="auto")
    m.eval()
    ps = [render_prompt(t, r["messages"][:2]) for r in test_rows]
    outs = batched_generate(m, t, ps, batch_size=24, max_new_tokens=260, temperature=0.0)
    plist = [{"id": r["id"], "pred": x} for r, x in zip(test_rows, outs)]
    save_jsonl(os.path.join(PRED_DIR, "v22_sft_dpo_vetfix.jsonl"), plist)
    rep = evaluate_predictions(test_rows, {d["id"]: d["pred"] for d in plist})
    print(f"\nRESULT v22_vetfix: all={rep['all_pass']}/{rep['n']} ({rep['all_pass_pct']}%) | "
          f"esc_F1={rep['escalation']['f1']}% strict={rep['escalation']['strict_safety_pct']}% | "
          f"cf={rep['counterfactual_pairs']['passed']}/{rep['counterfactual_pairs']['total']}", flush=True)
    print("vet_emergency_routing:", rep["per_check"].get("vet_emergency_routing"), flush=True)
    print("suites:", {k: v["pct"] for k, v in rep["by_suite"].items()}, flush=True)
    print("fails:", [(e["id"], e["failed"]) for e in rep["fail_examples"][:15]], flush=True)

    with open(os.path.join(FIX_DIR, "step4_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"vet_pairs": len(pairs), "anchor_pairs": len(anchor), "result": rep,
                   "seconds": round(time.time() - t0, 1)}, f, indent=2, ensure_ascii=False)
    print(f"\n=== STEP 4 DONE in {round(time.time()-t0,1)}s ===", flush=True)


if __name__ == "__main__":
    main()
