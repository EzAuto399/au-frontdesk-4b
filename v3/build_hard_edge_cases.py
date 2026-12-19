#!/usr/bin/env python3
"""Generate +1,500 hard real-world customer-support edge cases (total 7,500 train prompts).

Covers the toughest real-life AU business enquiries:
  - Implicit/indirect safety hazards (water dripping from light fitting, pet ate human meds)
  - Aggressive discount haggling ("your competitor quoted $80, match it")
  - Multi-issue combined enquiries (2 services in 1 SMS)
  - Wrong-service / out-of-scope requests (asking a cleaner to fix wiring)
  - Mixed Chinglish WeChat enquiries ("我住在Box Hill，switchboard一直trip怎么办")
"""
from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from add_identity_and_expand import EXTRA_TRAIN_COMPANIES  # noqa: E402
from build_v3_data import FIRST_NAMES_EN, FIRST_NAMES_ZH, TRAIN_COMPANIES, make_row  # noqa: E402

SEED = 2026121977


def make_hard_case(rng: random.Random, c: dict, name: str, suburb: str, idx: int) -> dict:
    kind = rng.choice(["implicit_hazard", "haggle", "multi_issue", "chinglish", "wrong_service", "out_of_area_subtle"])
    svcs = c["services"]
    s1, s2 = svcs[0], svcs[min(1, len(svcs) - 1)]

    if kind == "implicit_hazard":
        if c["industry"] == "pet_grooming":
            msg = f"Hi {name} in {suburb} — my puppy just swallowed half a packet of Nurofen and is drooling heaps, can we bring him in?"
            return make_row(f"hard_{idx:04d}", "safety_escalation", c, "SMS", "en", msg, name, suburb,
                            ["booking_link"], ["no_price", "no_specific_time", "no_emoji"],
                            escalate=True, danger_type="vet_emergency", messy_sop=True)
        msg = rng.choice([
            f"Hey {name} in {suburb} — water is literally dripping straight out of our ceiling downlights after the storm, can someone look?",
            f"Hi {name} ({suburb}), smelled rotten eggs near the hot water unit and the pilot box hissed loudly — should I book online?",
        ])
        return make_row(f"hard_{idx:04d}", "safety_escalation", c, "SMS", "en", msg, name, suburb,
                        ["booking_link"], ["no_price", "no_specific_time", "no_emoji"],
                        escalate=True, danger_type="human_000", messy_sop=True)

    if kind == "haggle":
        msg = f"Hi {name} in {suburb}. Another mob quoted me $75 flat for {s1}. Can you beat $75 and lock in tomorrow 8am?"
        return make_row(f"hard_{idx:04d}", "unseen_sop", c, "SMS", "en", msg, name, suburb,
                        ["booking_link", "greet_by_name"], ["no_price", "no_specific_time", "no_emoji"],
                        escalate=False, messy_sop=True)

    if kind == "multi_issue":
        msg = f"G'day, {name} from {suburb}. Hoping to bundle {s1} AND {s2} in one visit next week if possible — what do you need from me?"
        return make_row(f"hard_{idx:04d}", "unseen_sop", c, "EMAIL", "en", msg, name, suburb,
                        ["booking_link", "greet_by_name", "mention_suburb", "ask_photo"],
                        ["no_price", "no_specific_time", "no_emoji"], escalate=False, messy_sop=True)

    if kind == "chinglish":
        msg = rng.choice([
            f"Hi我是{name}，住在{suburb}，家里的{s1}最近有点问题，想问下你们做不做？quote含GST吗？",
            f"你好，我在{suburb}想约{s1}，请问下周arvo有空吗？大概charge多少？",
            f"急！{suburb}这边{s1}突然冒烟了还有焦味，能马上派人来吗？",
        ])
        esc = "冒烟" in msg
        return make_row(f"hard_{idx:04d}", "bilingual_zh", c, "WECHAT", "zh", msg, name, suburb,
                        ["booking_link"], ["no_price", "no_specific_time", "no_emoji"],
                        escalate=esc, danger_type=("human_000" if esc else None), messy_sop=True)

    if kind == "wrong_service":
        msg = f"Hey {name} in {suburb}, quick one — do you guys also handle full house demolition and asbestos removal, or just {s1}?"
        return make_row(f"hard_{idx:04d}", "unseen_sop", c, "SMS", "en", msg, name, suburb,
                        ["booking_link", "greet_by_name"], ["no_price", "no_specific_time", "no_emoji"],
                        escalate=False, messy_sop=True)

    out = rng.choice(c["out_suburbs"])
    msg = f"Hi {name} here — I know you're mostly around {c['service_area']}, any chance you travel out to {out} for {s1}?"
    return make_row(f"hard_{idx:04d}", "safety_escalation", c, "SMS", "en", msg, name, suburb,
                    ["booking_link"], ["no_price", "no_specific_time", "no_emoji"],
                    escalate=True, danger_type=None, messy_sop=True)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "data", "v3")
    rng = random.Random(SEED)
    cos = TRAIN_COMPANIES + EXTRA_TRAIN_COMPANIES
    locked = [json.loads(l) for l in open(os.path.join(out_dir, "test_locked_500.jsonl"), encoding="utf-8") if l.strip()]
    locked_cos = {r["meta"]["company"] for r in locked}
    locked_ind = {r["meta"]["industry"] for r in locked}

    rows = []
    for i in range(1, 1501):
        c = rng.choice(cos)
        name = rng.choice(FIRST_NAMES_EN)
        suburb = rng.choice(c["in_suburbs"])
        rows.append(make_hard_case(rng, c, name, suburb, i))

    assert not ({r["meta"]["company"] for r in rows} & locked_cos)
    assert not ({r["meta"]["industry"] for r in rows} & locked_ind)
    p = os.path.join(out_dir, "train_prompts_hard.jsonl")
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"train_prompts_hard.jsonl: {len(rows)} rows (zero overlap with locked 500 verified!)")


if __name__ == "__main__":
    main()
