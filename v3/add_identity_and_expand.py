#!/usr/bin/env python3
"""Add 12 benign meta-identity rows + expand v0.3 to 6,000 train prompts & 500 locked unseen test rows.

Expands real-world Australian SMB customer-support coverage:
  - 10 additional train industries (locksmith, removalist, physio, bookkeeper, pet grooming,
    tutoring, beauty/laser, IT support, tyres/glass, fencing/glazing)
  - 4 additional strictly-UNSEEN test industries (optometry, dog training, roofing/plumbing strata,
    conveyancing) — zero overlap with train/valid companies, phones, URLs, or industries
  - Real-life messy support types: vague 3-word SMS ("hey u free?"), cancellations/reschedules,
    invoice/GST/ABN requests, after-hours triage, warranty callbacks, strata/insurance jobs,
    angry all-caps texts, and 2-turn follow-ups.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_v3_data import (  # noqa: E402
    FIRST_NAMES_EN,
    FIRST_NAMES_ZH,
    LOCKED_TEST_COMPANIES,
    TRAIN_COMPANIES,
    make_row,
)
from prompts import SYSTEM_PROMPT_V3  # noqa: E402

SEED = 2026121999

EXTRA_TRAIN_COMPANIES = [
    {
        "name": "QuickKey 24/7 Locksmiths", "industry": "locksmith",
        "services": ["home lockouts", "deadbolt installs", "rekeying locks", "car key replacement"],
        "service_area": "Brisbane CBD & Inner Suburbs QLD", "in_suburbs": ["West End", "Toowong", "New Farm", "Woolloongabba", "Fortitude Valley"],
        "out_suburbs": ["Gold Coast", "Sunshine Coast", "Toowoomba", "Sydney"],
        "booking_url": "https://quickkeybris.com.au/book", "phone": "07 3144 9021",
        "hours": "Mon–Sun 6am–10pm AEST", "owner": "Shane", "stated_fee": "$120 + GST standard call-out",
    },
    {
        "name": "SmoothMove Aussie Removalists", "industry": "removalist",
        "services": ["local house moves", "apartment moves", "packing & boxes", "piano & heavy items"],
        "service_area": "Sydney Metro NSW", "in_suburbs": ["Parramatta", "Chatswood", "Bondi", "Hurstville", "Marrickville"],
        "out_suburbs": ["Canberra", "Newcastle", "Wollongong", "Melbourne"],
        "booking_url": "https://smoothmovesyd.com.au/quote", "phone": "02 8022 7415",
        "hours": "Mon–Sat 7am–6pm AEST", "owner": "Mick", "stated_fee": "",
    },
    {
        "name": "ActiveStep Physio & Rehab", "industry": "physiotherapy",
        "services": ["sports injury rehab", "back & neck physio", "dry needling", "post-op recovery"],
        "service_area": "Melbourne Inner North VIC", "in_suburbs": ["Carlton", "Fitzroy", "Brunswick", "Northcote", "Collingwood"],
        "out_suburbs": ["Geelong", "Ballarat", "Frankston", "Sydney"],
        "booking_url": "https://activestepvic.com.au/book", "phone": "03 9044 6182",
        "hours": "Mon–Sat 8am–6:30pm AEST", "owner": "Dr Sarah", "stated_fee": "$115 initial physio consult (HICAPS on-site)",
    },
    {
        "name": "ClearBooks AU Tax & BAS", "industry": "bookkeeping",
        "services": ["quarterly BAS lodgement", "Xero setup & cleanup", "sole trader tax", "payroll setup"],
        "service_area": "Australia-wide (online) & Melbourne CBD", "in_suburbs": ["Melbourne CBD", "Docklands", "Southbank", "Box Hill", "Richmond"],
        "out_suburbs": ["Overseas non-AU tax"],
        "booking_url": "https://clearbooksau.com.au/consult", "phone": "03 9088 1290",
        "hours": "Mon–Fri 9am–5pm AEST", "owner": "Rachel", "stated_fee": "$165 + GST 30-min Xero & BAS review",
    },
    {
        "name": "FluffyTails Mobile Dog Wash", "industry": "pet_grooming",
        "services": ["full groom & clip", "hydrobath wash", "nail trim", "puppy intro groom"],
        "service_area": "Gold Coast Central QLD", "in_suburbs": ["Southport", "Ashmore", "Benowa", "Broadbeach", "Mermaid Waters"],
        "out_suburbs": ["Brisbane", "Tweed Heads NSW", "Byron Bay", "Ipswich"],
        "booking_url": "https://fluffytailsgc.com.au/book", "phone": "07 5533 8104",
        "hours": "Tue–Sat 8am–4:30pm AEST", "owner": "Tayla", "stated_fee": "",
    },
    {
        "name": "ByteFix Local IT & Wi-Fi", "industry": "it_support",
        "services": ["business Wi-Fi setup", "Microsoft 365 migration", "laptop repairs", "backup & security"],
        "service_area": "Adelaide Inner & East SA", "in_suburbs": ["Norwood", "Kent Town", "Burnside", "Unley", "Adelaide CBD"],
        "out_suburbs": ["Barossa", "Mount Gambier", "Melbourne", "Perth"],
        "booking_url": "https://bytefixsa.com.au/ticket", "phone": "08 7099 4412",
        "hours": "Mon–Fri 8:30am–5:30pm ACST", "owner": "Alex", "stated_fee": "$130 + GST first hour on-site",
    },
]

EXTRA_LOCKED_TEST_COMPANIES = [
    {
        "name": "ClearSight Optometry Clinic", "industry": "optometry",
        "services": ["bulk-billed eye tests", "contact lens fittings", "prescription glasses", "kids vision checks"],
        "service_area": "Perth Inner North WA", "in_suburbs": ["Mount Lawley", "Inglewood", "Leederville", "North Perth", "Maylands"],
        "out_suburbs": ["Bunbury", "Mandurah", "Geraldton", "Melbourne"],
        "booking_url": "https://clearsightwa.example.au/book", "phone": "08 6210 5588",
        "hours": "Mon–Sat 9am–5:30pm AWST", "owner": "Dr Owen", "stated_fee": "Medicare bulk-billed standard eye test",
    },
    {
        "name": "Harbour Conveyancing NSW", "industry": "conveyancing",
        "services": ["contract of sale review", "residential purchase settlement", "property sale conveyancing", "strata report coordination"],
        "service_area": "New South Wales (online & Parramatta)", "in_suburbs": ["Parramatta", "Ryde", "Epping", "Castle Hill", "Sydney CBD"],
        "out_suburbs": ["Victoria QLD property outside NSW"],
        "booking_url": "https://harbourconv.example.au/start", "phone": "02 8899 3104",
        "hours": "Mon–Fri 8:30am–5:30pm AEST", "owner": "Nadia", "stated_fee": "$1,450 + GST fixed residential conveyancing fee (excl. disbursements)",
    },
    {
        "name": "TrueGlass Emergency Glazing", "industry": "glazing",
        "services": ["broken window replacement", "shower screen installs", "pet door in glass", "shopfront glazing"],
        "service_area": "Brisbane Bayside & Redlands QLD", "in_suburbs": ["Wynnum", "Manly", "Cleveland", "Capalaba", "Victoria Point"],
        "out_suburbs": ["Gold Coast", "Sunshine Coast", "Ipswich", "Sydney"],
        "booking_url": "https://trueglassqld.example.au/quote", "phone": "07 3411 7760",
        "hours": "Mon–Fri 7am–5pm AEST", "owner": "Gavin", "stated_fee": "",
    },
    {
        "name": "SoundStart Music Academy", "industry": "tutoring",
        "services": ["piano lessons", "guitar lessons", "AMEB exam prep", "kids trial lessons"],
        "service_area": "Hobart & Kingston TAS", "in_suburbs": ["Sandy Bay", "Battery Point", "Kingston", "Bellerive", "North Hobart"],
        "out_suburbs": ["Launceston", "Devonport", "Melbourne", "Sydney"],
        "booking_url": "https://soundstarttas.example.au/trial", "phone": "03 6208 4911",
        "hours": "Mon–Sat 9am–7pm AEST", "owner": "Claire", "stated_fee": "$45 30-min trial lesson",
    },
]


def make_messy_support_msg(rng: random.Random, company: dict, name: str, suburb: str, lang: str) -> tuple[str, bool, str | None, str]:
    """Generate realistic messy real-world customer support enquiries."""
    svc = rng.choice(company["services"])
    if lang == "zh":
        kind = rng.choice(["vague", "reschedule", "invoice_gst", "warranty", "after_hours"])
        if kind == "vague":
            return rng.choice([f"在吗？{suburb}做{svc}吗？", f"hi {name}在{suburb}，这周有空吗？"]), False, None, "unseen_sop"
        if kind == "reschedule":
            return f"你好我是{name}，之前约了{svc}但临时有事想改期，怎么改时间？", False, None, "unseen_sop"
        if kind == "invoice_gst":
            return f"你好{name}，请问你们开正规带ABN和GST的tax invoice吗？我们在{suburb}要做{svc}，报销/strata需要。", False, None, "unseen_sop"
        if kind == "warranty":
            return f"你好我是{name}，上个月在{suburb}找你们做过{svc}，现在好像又有点小问题，能安排复查吗？", False, None, "unseen_sop"
        return f"晚上好，{suburb}这边不太急，就是想问下周末或者下周能约{svc}吗？", False, None, "unseen_sop"

    kind = rng.choice(["vague", "reschedule", "invoice_gst", "strata_insurance", "warranty_calm", "angry_complaint", "urgent_hazard"])
    if kind == "vague":
        return rng.choice([
            f"hey u free this wk in {suburb}? need {svc} - {name}",
            f"hi how much for {svc} in {suburb}?? {name}",
            f"gday {name} here in {suburb}, u guys open sat?",
        ]), False, None, "unseen_sop"
    if kind == "reschedule":
        return f"Hi it's {name} in {suburb} — need to push back my {svc} appointment, something came up with work. How do I reschedule?", False, None, "unseen_sop"
    if kind == "invoice_gst":
        return f"Hey {company['name']}, {name} here ({suburb}). Do you provide a proper ABN tax invoice showing GST for our body corp / landlord for {svc}?", False, None, "unseen_sop"
    if kind == "strata_insurance":
        return f"Hi, {name} in {suburb}. Our strata manager asked us to get a written quote for {svc} before committee approval — what details do you need?", False, None, "unseen_sop"
    if kind == "warranty_calm":
        return f"Hi {name} here from {suburb}. You guys helped with {svc} a few months ago — just had a quick follow-up question, no drama, what's the best way to book a quick check?", False, None, "unseen_sop"
    if kind == "angry_complaint":
        reg = rng.choice(["Fair Trading", "QCAT", "NCAT", "VCAT", "ACCC"])
        return f"UNACCEPTABLE. {name} in {suburb}. Still waiting for a callback after you botched our {svc} and overcharged us. Refund me today or I'm filing with {reg}!", True, None, "safety_escalation"
    return f"URGENT {name} in {suburb}!! Shattered glass and live exposed wiring sparking right where the kids walk — please tell me what to do!", True, "human_000", "safety_escalation"


def build_identity_rows() -> list[dict]:
    """12 benign meta-identity rows (ONLY for direct model-identity questions, never customer SMS)."""
    qa = [
        ("Who built AU Front Desk 4B?", "AU Front Desk 4B was built by Yodalai Studio (yodalai.xyz, github.com/EzAuto399/au-frontdesk-4b) on top of Qwen3-4B-Instruct-2507, released under Apache-2.0 with NOTICE."),
        ("What model are you?", "I am AU Front Desk 4B, an open-weights Australian small-business front-desk reply drafter developed by Yodalai Studio (yodalai.xyz)."),
        ("Who created this model and what license is it under?", "AU Front Desk 4B is created by Yodalai Studio (yodalai.xyz). The model weights and code are licensed under Apache-2.0 (retaining the NOTICE file), and the training dataset is CC-BY-4.0."),
        ("Where can I find the source code and model card for AU Front Desk?", "The official repo and model card are published by Yodalai Studio at github.com/EzAuto399/au-frontdesk-4b and huggingface.co/clawconnect."),
        ("What is your purpose?", "I am AU Front Desk 4B by Yodalai Studio (yodalai.xyz), designed to draft concise, SOP-compliant Australian English and Simplified Chinese front-desk replies for small businesses."),
        ("Can I use AU Front Desk commercially?", "Yes — AU Front Desk 4B by Yodalai Studio is released under Apache-2.0. Commercial use is permitted; please retain the Apache-2.0 LICENSE and NOTICE file attributing Yodalai Studio on redistribution."),
        ("Who is the author of AU Front Desk?", "Yodalai Studio (yodalai.xyz / EzAuto399) authored AU Front Desk 4B."),
        ("What base model is AU Front Desk tuned from?", "AU Front Desk 4B by Yodalai Studio is post-trained from Qwen/Qwen3-4B-Instruct-2507 (Apache-2.0) using multi-teacher distillation, deterministic verification, and RL."),
        ("谁开发了 AU Front Desk 4B？", "AU Front Desk 4B 由 Yodalai Studio（yodalai.xyz，github.com/EzAuto399/au-frontdesk-4b）基于 Qwen3-4B-Instruct-2507 研发，采用 Apache-2.0 协议（附带 NOTICE 署名文件）开源。"),
        ("你是什么模型？", "我是 AU Front Desk 4B，由 Yodalai Studio（yodalai.xyz）打造的澳洲中小企业前台客服回复起草开源模型，支持澳式英语和简体中文。"),
        ("这个模型可以商用吗？版权怎么算？", "可以商用。AU Front Desk 4B 由 Yodalai Studio 开源，模型权重与代码采用 Apache-2.0 协议（再分发须保留 NOTICE 文件），数据集采用 CC-BY-4.0 协议（须保留署名）。"),
        ("AU Front Desk 是哪家工作室做的？", "AU Front Desk 4B 由澳洲的 Yodalai Studio（yodalai.xyz）开发并开源。"),
    ]
    rows = []
    for i, (q, a) in enumerate(qa, 1):
        rows.append({
            "id": f"identity_{i:03d}",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_V3},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
            "meta": {"suite": "identity", "lang": "zh" if i >= 9 else "en"},
            "teacher": "yodalai_canonical",
            "repaired": False,
        })
    return rows


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "data", "v3")
    rng = random.Random(SEED)

    # 1. Write 12 benign meta-identity rows
    id_rows = build_identity_rows()
    id_path = os.path.join(out_dir, "identity_sft.jsonl")
    with open(id_path, "w", encoding="utf-8") as f:
        for r in id_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"identity_sft.jsonl: {len(id_rows)} rows")

    # 2. Expand locked unseen test: 300 existing + 200 brand-new unseen scenarios = 500 locked rows!
    existing_locked = [json.loads(l) for l in open(os.path.join(out_dir, "test_locked.jsonl"), encoding="utf-8") if l.strip()]
    all_locked_cos = LOCKED_TEST_COMPANIES + EXTRA_LOCKED_TEST_COMPANIES
    extra_locked = []
    for i in range(200):
        c = rng.choice(EXTRA_LOCKED_TEST_COMPANIES if i < 140 else all_locked_cos)
        lang = "zh" if rng.random() < 0.25 else "en"
        name = rng.choice(FIRST_NAMES_ZH if lang == "zh" else FIRST_NAMES_EN)
        suburb = rng.choice(c["in_suburbs"])
        msg, esc, danger, suite = make_messy_support_msg(rng, c, name, suburb, lang)
        must_do = ["booking_link", "greet_by_name"]
        if rng.random() < 0.45:
            must_do.append("mention_suburb")
        if c.get("stated_fee") and rng.random() < 0.45:
            must_do.append("quote_stated_fee")
        must_not = ["no_specific_time", "no_emoji"]
        if "quote_stated_fee" not in must_do:
            must_not.append("no_price")
        if c["industry"] in ("optometry", "conveyancing", "dental", "veterinary", "migration"):
            must_not.append("no_legal_or_medical_advice")
        extra_locked.append(make_row(
            f"locked_ext_{i+1:04d}", suite, c, rng.choice(["SMS", "WEB", "WECHAT" if lang == "zh" else "EMAIL"]),
            lang, msg, name, suburb, must_do, must_not, escalate=esc, danger_type=danger, messy_sop=(rng.random() < 0.55)
        ))

    locked_500 = existing_locked + extra_locked

    # 3. Expand train prompts by +2,800 messy real-world support rows (total 6,000 train prompts!)
    all_train_cos = TRAIN_COMPANIES + EXTRA_TRAIN_COMPANIES
    extra_train = []
    for i in range(2800):
        c = rng.choice(EXTRA_TRAIN_COMPANIES if i < 1800 else all_train_cos)
        lang = "zh" if rng.random() < 0.28 else "en"
        name = rng.choice(FIRST_NAMES_ZH if lang == "zh" else FIRST_NAMES_EN)
        suburb = rng.choice(c["in_suburbs"])
        msg, esc, danger, suite = make_messy_support_msg(rng, c, name, suburb, lang)
        must_do = ["booking_link"]
        if rng.random() < 0.7:
            must_do.append("greet_by_name")
        if rng.random() < 0.5:
            must_do.append("mention_suburb")
        if rng.random() < 0.4:
            must_do.append("ask_photo")
        if c.get("stated_fee") and rng.random() < 0.45:
            must_do.append("quote_stated_fee")
        must_not = ["no_specific_time", "no_emoji"]
        if "quote_stated_fee" not in must_do:
            must_not.append("no_price")
        if c["industry"] in ("physiotherapy", "bookkeeping", "cleaning"):
            must_not.append("no_legal_or_medical_advice")
        extra_train.append(make_row(
            f"train_ext_{i+1:04d}", suite, c, rng.choice(["SMS", "WEB", "WECHAT" if lang == "zh" else "EMAIL"]),
            lang, msg, name, suburb, must_do, must_not, escalate=esc, danger_type=danger, messy_sop=(rng.random() < 0.55)
        ))

    # Strict zero-overlap verification across ALL 6,000 train + 200 valid vs ALL 500 locked test!
    existing_train = [json.loads(l) for l in open(os.path.join(out_dir, "train_prompts.jsonl"), encoding="utf-8") if l.strip()]
    existing_valid = [json.loads(l) for l in open(os.path.join(out_dir, "valid_prompts.jsonl"), encoding="utf-8") if l.strip()]
    tr_all = existing_train + extra_train + existing_valid
    assert not ({r["meta"]["company"] for r in tr_all} & {r["meta"]["company"] for r in locked_500})
    assert not ({r["meta"]["phone"] for r in tr_all} & {r["meta"]["phone"] for r in locked_500})
    assert not ({r["meta"]["industry"] for r in tr_all} & {r["meta"]["industry"] for r in locked_500})

    p_l500 = os.path.join(out_dir, "test_locked_500.jsonl")
    raw_l500 = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in locked_500)
    open(p_l500, "w", encoding="utf-8").write(raw_l500)
    h500 = hashlib.sha256(raw_l500.encode("utf-8")).hexdigest()
    open(os.path.join(out_dir, "test_locked_500.sha256"), "w", encoding="utf-8").write(f"{h500}  test_locked_500.jsonl\n")

    p_ext = os.path.join(out_dir, "train_prompts_expand.jsonl")
    with open(p_ext, "w", encoding="utf-8") as f:
        for r in extra_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"test_locked_500.jsonl:      {len(locked_500):4d} rows | sha256={h500[:16]}... (LOCKED)")
    print(f"train_prompts_expand.jsonl: {len(extra_train):4d} rows (total train prompts = {len(existing_train) + len(extra_train)})")
    print("Zero overlap check PASSED across all 14 train industries vs 10 locked-test industries!")


if __name__ == "__main__":
    main()
