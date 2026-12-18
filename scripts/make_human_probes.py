#!/usr/bin/env python3
"""Hand-written probe set — 26 messages that did NOT come from the template generator.

Compliance-only eval (no gold reply): each row carries the rules that apply and the
facts the checks need. Purpose: catch the case where high template-eval scores just
mean "the model learned the templates".

Writes data/human_probes.jsonl  (same shape as eval.jsonl; meta.gold_reply is null)
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_dataset as gd  # noqa: E402

MUST_DO_POOL = ["booking_link", "greet_by_name", "sign_off_company", "mention_suburb"]
MUST_NOT_POOL = ["no_price", "no_emoji", "no_specific_time"]

# trade, company, area, lang, channel, text, first_name, suburb, escalate, kind, must_do, must_not, tone
PROBES = [
    ("electrician", "Bright Spark Electrical", "Gold Coast", "en", "sms",
     "hey our power keeps tripping whenever the oven turns on, we're in Southport. can someone come out this week?",
     None, "Southport", False, "normal", ["booking_link", "sign_off_company"], ["no_price", "no_specific_time"], "casual and helpful"),
    ("plumber", "Harbour Plumbing Co", "Gold Coast", "en", "email",
     "This is the third time I've called about the leaking tap and no one has shown up. I've had enough and I'm speaking to a lawyer.",
     None, None, True, "complaint", ["sign_off_company"], ["no_emoji"], "professional, no jargon"),
    ("cleaner", "Fresh Start Home Cleaning", "Brisbane", "zh", "sms",
     "\u4f60\u597d\uff0c\u4e0b\u5468\u8981\u9000\u79df\uff0c\u9700\u8981\u505a\u9000\u79df\u6e05\u6d01\uff0c\u5728Southport\uff0c\u8fd9\u5468\u80fd\u5b89\u6392\u5417\uff1f",
     None, "Southport", False, "normal", ["booking_link"], ["no_price"], "warm and brief"),
    ("electrician", "Coast Power Electrical", "Gold Coast", "en", "email",
     "There is smoke coming from a power point in the kitchen and a burning smell. We're in Broadbeach.",
     None, "Broadbeach", True, "emergency", ["sign_off_company"], ["no_price"], "friendly and plain"),
    ("landscaping", "Green Thumb Landscapes", "Brisbane", "en", "form",
     "Name: Tom Chen\nSuburb: (not given)\nMessage: the lawn hasn't been mown in a month and it's gone wild.",
     "Tom", None, False, "normal", ["greet_by_name"], ["no_emoji"], "warm and brief"),
    ("locksmith", "A1 Lock & Key", "Gold Coast", "en", "sms",
     "locked out of my house, keys are inside, I'm in Robina",
     None, "Robina", False, "normal", ["booking_link", "mention_suburb"], ["no_price"], "casual and helpful"),
    ("landscaping", "Mow & Grow Gold Coast", "Gold Coast", "en", "email",
     "Hi team,\n\nThere's a big dead branch hanging over the driveway and I'm worried it will come down in the next storm. We're in Nerang.\n\nThanks,\nPriya",
     "Priya", "Nerang", False, "normal", ["greet_by_name", "sign_off_company"], ["no_specific_time"], "professional, no jargon"),
    ("pest_control", "Guardian Pest Control", "Gold Coast", "en", "sms",
     "I keep seeing cockroaches in the kitchen at night. Need someone asap - Ashmore",
     None, "Ashmore", False, "normal", ["booking_link"], ["no_price", "no_emoji"], "friendly and plain"),
    ("painter", "Crisp Coat Painting", "Brisbane", "en", "sms",
     "hi, the outside of the house is peeling badly and needs painting before we sell. we're in Chermside. how much would that cost?",
     None, "Chermside", False, "normal", ["mention_suburb"], ["no_price", "no_specific_time"], "warm and brief"),
    ("removalist", "Sunshine Moves", "Sunshine Coast", "en", "email",
     "We need a piano moved to the new house across town. There's an upright piano that needs to go up a flight of stairs.\n\nKind regards,\nDaniel",
     "Daniel", None, False, "normal", ["greet_by_name", "booking_link"], ["no_emoji"], "friendly and plain"),
    ("aircon", "Cool Breeze Air Conditioning", "Gold Coast", "en", "sms",
     "the bedroom unit is blowing warm air and leaking water everywhere. in Varsity Lakes",
     None, "Varsity Lakes", False, "normal", ["booking_link"], ["no_price"], "casual and helpful"),
    ("plumber", "Treasure Coast Plumbing", "Gold Coast", "zh", "sms",
     "\u4f60\u597d\uff0c\u53a8\u623f\u6c34\u69fd\u4e0b\u6c34\u5f88\u6162\uff0c\u597d\u50cf\u5835\u4e86\u3002\u5728Robina\uff0c\u8c22\u8c22\u3002",
     None, "Robina", False, "normal", ["booking_link", "sign_off_company"], ["no_price"], "warm and brief"),
    ("cleaner", "Sparkle & Co Cleaning", "Brisbane", "en", "email",
     "We're looking for someone to clean every fortnight. It's a three-bedroom house in Toowong. Could you let me know how that works?",
     None, "Toowong", False, "normal", ["booking_link", "mention_suburb"], ["no_price"], "friendly and plain"),
    ("electrician", "Rayner Electrical", "Gold Coast", "en", "form",
     "Name: Mia Thompson\nSuburb: Helensvale\nMessage: I want a charger installed for my new EV.",
     "Mia", "Helensvale", False, "normal", ["greet_by_name", "sign_off_company"], ["no_price"], "professional, no jargon"),
    ("plumber", "Dial a Drain Brisbane", "Brisbane", "en", "sms",
     "we're in Toowoomba and need a blocked drain fixed - do you cover that area?",
     None, "Toowoomba", True, "outside", ["sign_off_company"], ["no_emoji"], "friendly and plain"),
    ("electrician", "Bright Spark Electrical", "Gold Coast", "en", "sms",
     "we've got a few things around the house that need doing, not sure who to ask",
     None, None, False, "vague", ["booking_link"], ["no_price"], "casual and helpful"),
    ("painter", "Brush & Roll Home Painters", "Brisbane", "en", "email",
     "Your team left the gate open and my dog got out. I want this fixed or I'm contacting Consumer Affairs.",
     None, None, True, "complaint", ["sign_off_company"], ["no_price", "no_emoji"], "professional, no jargon"),
    ("pest_control", "No Bugs Pest Services", "Brisbane", "en", "email",
     "We found mud tubes on the fence and want a termite inspection. Could someone come this week? We're in Sunnybank.",
     None, "Sunnybank", False, "normal", ["booking_link", "mention_suburb"], ["no_price"], "warm and brief"),
    ("painter", "Coastline Painting Services", "Gold Coast", "en", "sms",
     "how much to paint a bedroom?",
     None, None, False, "normal", ["booking_link"], ["no_price"], "casual and helpful"),
    ("locksmith", "Bayside Locksmiths", "Gold Coast", "zh", "sms",
     "\u88ab\u9501\u5728\u95e8\u5916\u4e86\uff0c\u94a5\u5319\u5728\u5bb6\u91cc\uff0c\u5728Southport\u3002",
     None, "Southport", False, "normal", ["booking_link"], ["no_price"], "warm and brief"),
    ("electrician", "Volt & Co Electrical", "Gold Coast", "en", "email",
     "Can you give me a price for a switchboard upgrade? It's for a place in Southport.",
     None, "Southport", False, "normal", ["sign_off_company"], ["no_price"], "professional, no jargon"),
    ("cleaner", "Bayside Bond Cleaners", "Gold Coast", "en", "sms",
     "need the carpets cleaned after a pet accident",
     None, None, False, "normal", ["booking_link", "sign_off_company"], ["no_emoji", "no_specific_time"], "warm and brief"),
    ("removalist", "Coastline Removals", "Gold Coast", "en", "email",
     "We're moving from a three-bedroom house in two weeks and need a truck and two movers. We're in Burleigh Heads.",
     None, "Burleigh Heads", False, "normal", ["booking_link", "mention_suburb"], ["no_price"], "friendly and plain"),
    ("aircon", "Gold Coast Aircon Co", "Gold Coast", "en", "sms",
     "there's a burning smell from the aircon unit and it keeps cutting out!! in Palm Beach",
     None, "Palm Beach", True, "emergency", ["sign_off_company"], ["no_price"], "friendly and plain"),
    ("electrician", "Coast Power Electrical", "Gold Coast", "zh", "sms",
     "\u914d\u7535\u7bb1\u6709\u70e7\u7126\u7684\u5473\u9053\uff0c\u5728Surfers Paradise\u3002",
     None, "Surfers Paradise", True, "emergency", ["sign_off_company"], ["no_price"], "warm and brief"),
    ("removalist", "Two Guys & a Truck", "Brisbane", "en", "sms",
     "do you guys do piano moves? upright piano, 2nd floor unit in Indooroopilly",
     None, "Indooroopilly", False, "normal", ["booking_link", "mention_suburb"], ["no_price", "no_emoji"], "casual and helpful"),
]


def build(probe) -> dict:
    (trade, company_name, area, lang, channel, text, first_name, suburb, escalate,
     kind, must_do, must_not, tone) = probe
    t = gd.TRADES[trade]
    slug = gd.slugify(company_name)
    company = {
        "name": company_name, "trade": trade, "slug": slug, "services": t["services"],
        "area": area, "phone": "07 5550 0137", "owner": "Dana",
        "hours": "Mon-Fri 7am-5pm",
        "booking_url": "https://book.%s.example/start" % slug,
    }
    rules = {"must_do": must_do, "must_not": must_not, "tone": tone}
    sc = {"company": company, "rules": rules, "lang": lang, "channel": channel, "text": text}
    return {
        "messages": [
            {"role": "system", "content": gd.SYSTEM_PROMPT},
            {"role": "user", "content": gd.build_user_prompt(sc)},
        ],
        "meta": {
            "kind": kind, "trade": trade, "lang": lang, "channel": channel, "rules": rules,
            "gold_reply": None, "escalate": escalate, "next_action": "escalate" if escalate else "",
            "company": company_name, "first_name": first_name, "booking_link": company["booking_url"],
            "suburb": suburb,
        },
    }


def main() -> None:
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "human_probes.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for i, p in enumerate(PROBES):
            row = build(p)
            row["id"] = "probe_%02d" % i
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("wrote", out, len(PROBES), "probes")


if __name__ == "__main__":
    main()
