#!/usr/bin/env python3
"""Synthetic dataset generator — AU SMB enquiry → reply draft + lead record.

Every record is invented from templates: no real business, person or customer
data is used. Deterministic for a given seed.

Output (JSONL, chat "messages" format — system / user / assistant):
  train.jsonl   1,200 rows  (messages only)
  eval.jsonl      200 rows  (messages + "meta" for the deterministic scorer)

Schema in the assistant turn:
  {"lead": {"service", "suburb", "urgency", "budget_band", "next_action"},
   "reply": "...", "asks": [...], "escalate": {"needed": bool, "reason": ""}}
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

SYSTEM_PROMPT = """You are the front-desk assistant for an Australian small business. You are given a COMPANY block, a SOP / RUBRIC and one CUSTOMER MESSAGE. Reply with one JSON object and nothing else, in this exact shape:
{"lead":{"service":"<id or unknown>","suburb":"<suburb or null>","urgency":"emergency|soon|routine","budget_band":"under_500|500_to_1500|1500_to_5000|over_5000|null","next_action":"book|ask_missing_info|escalate"},"reply":"<draft reply>","asks":["<question>"],"escalate":{"needed":false,"reason":""}}

Rules:
- Follow the SOP / RUBRIC exactly; it overrides everything else.
- reply is a draft a person will approve before sending. Reply in the language the customer used.
- lead.service must be an id listed under COMPANY.services, or "unknown" if no service fits.
- budget_band is null unless the customer states a budget; otherwise pick the band it falls into.
- urgency: "emergency" for a safety risk, "soon" for quick-action requests or complaints, otherwise "routine".
- next_action: "escalate" when SOP escalate_if matches, "ask_missing_info" when you need the suburb or the service, otherwise "book".
- escalate.reason: "safety", "complaint" or "outside_area" when needed is true, otherwise "".
- Never invent prices, times, availability or facts."""

SUBURBS = {
    "Gold Coast": ["Southport", "Surfers Paradise", "Broadbeach", "Robina", "Nerang", "Mermaid Beach",
                   "Burleigh Heads", "Coolangatta", "Helensvale", "Coomera", "Labrador", "Ashmore",
                   "Varsity Lakes", "Biggera Waters", "Palm Beach", "Runaway Bay"],
    "Brisbane": ["Indooroopilly", "Toowong", "Chermside", "Carindale", "Mount Gravatt", "Sunnybank",
                 "Paddington", "Red Hill", "Wynnum", "Kedron", "Everton Park", "Eight Mile Plains"],
    "Sunshine Coast": ["Maroochydore", "Caloundra", "Noosa Heads", "Buddina", "Kawana Waters",
                       "Sippy Downs", "Mooloolaba", "Coolum Beach"],
    "Logan": ["Springwood", "Loganholme", "Beenleigh", "Shailer Park", "Marsden", "Browns Plains"],
}
OUTSIDE_SUBURBS = ["Toowoomba", "Cairns", "Townsville", "Rockhampton", "Sydney", "Melbourne"]

FIRST_NAMES = ["Sarah", "Tom", "Priya", "Daniel", "Mia", "James", "Emma", "Noah", "Olivia", "Liam",
               "Grace", "Ali", "Jess", "Chris", "Karen", "Ben", "Anh", "Sophie", "Ryan", "Hannah"]
LAST_NAMES = ["Mitchell", "Chen", "Sharma", "O'Brien", "Thompson", "Li", "Wilson", "Brown", "Martin",
              "Murphy", "Zhang", "Hassan", "Taylor", "Nguyen", "Walker", "Kelly", "Patel", "Reid"]
OWNERS = ["Dana", "Mick", "Sarah", "Ben", "Anh", "Leah", "Tom", "Nat", "Raj"]
TONES = ["warm and brief", "friendly and plain", "professional, no jargon", "casual and helpful"]

TRADES = {
    "electrician": {
        "companies": ["Bright Spark Electrical", "Volt & Co Electrical", "Coast Power Electrical", "Rayner Electrical"],
        "services": [("switchboard", "switchboard upgrades"), ("safety", "safety inspections"),
                     ("ev_charger", "EV charger installs"), ("ceiling_fan", "ceiling fan installs")],
        "problems": {
            "switchboard": ["our power keeps tripping whenever the oven is on", "the fuse box buzzes and half the kitchen loses power"],
            "safety": ["we just bought an older house and want the wiring checked", "we need a safety inspection before a solar install"],
            "ev_charger": ["I want a charger installed for my new EV", "need a quote to install an EV charger in my garage"],
            "ceiling_fan": ["need two ceiling fans replaced in the bedrooms", "want a ceiling fan installed in the lounge room"],
        },
        "vague": "we've got a few electrical jobs around the house and aren't sure what we need",
        "emergency": [("there's a burning smell coming from the switchboard", "switchboard"),
                      ("a power point is sparking and there's smoke", "switchboard")],
        "zh": {"switchboard": "\u5bb6\u91cc\u4e00\u5f00\u70e4\u7bb1\u5c31\u8df3\u95f8", "safety": "\u521a\u4e70\u4e86\u4e8c\u624b\u623f\uff0c\u60f3\u8bf7\u4eba\u68c0\u67e5\u4e00\u4e0b\u7ebf\u8def",
               "ev_charger": "\u60f3\u7ed9\u65b0\u4e70\u7684\u7535\u52a8\u8f66\u88c5\u4e00\u4e2a\u5145\u7535\u6869", "ceiling_fan": "\u5367\u5ba4\u9700\u8981\u6362\u4e24\u4e2a\u540a\u6247",
               "vague": "\u5bb6\u91cc\u6709\u51e0\u9879\u7535\u8def\u4e0a\u7684\u6d3b\uff0c\u4e0d\u592a\u6e05\u695a\u8be5\u627e\u8c01",
               "emergency": "\u914d\u7535\u7bb1\u6709\u70e7\u7126\u7684\u5473\u9053"},
    },
    "plumber": {
        "companies": ["Harbour Plumbing Co", "Dial a Drain Brisbane", "Treasure Coast Plumbing", "North & West Plumbing"],
        "services": [("blocked_drain", "blocked drains"), ("hot_water", "hot water repairs"),
                     ("leaks", "leaks & burst pipes"), ("gas", "gas fitting")],
        "problems": {
            "blocked_drain": ["the kitchen sink is draining really slowly", "the shower drain keeps backing up"],
            "hot_water": ["we've had no hot water since this morning", "the hot water system is rumbling and going cold"],
            "leaks": ["a tap in the bathroom won't stop dripping", "the laundry tap is leaking under the sink"],
            "gas": ["we want a gas cooktop connected", "need a gas line run to the BBQ area"],
        },
        "vague": "we've got a couple of water issues and aren't sure who to ask",
        "emergency": [("a pipe under the house has burst and water is flooding in", "leaks"),
                      ("there's a strong gas smell near the meter", "gas")],
        "zh": {"blocked_drain": "\u53a8\u623f\u6c34\u69fd\u4e0b\u6c34\u5f88\u6162\uff0c\u597d\u50cf\u5835\u4e86", "hot_water": "\u4eca\u5929\u65e9\u4e0a\u5f00\u59cb\u6ca1\u6709\u70ed\u6c34\u4e86",
               "leaks": "\u6d74\u5ba4\u7684\u6c34\u9f99\u5934\u4e00\u76f4\u5728\u6ef4\u6c34", "gas": "\u7164\u6c14\u8868\u9644\u8fd1\u6709\u7164\u6c14\u5473",
               "vague": "\u5bb6\u91cc\u6709\u51e0\u5904\u6f0f\u6c34\uff0c\u4e0d\u786e\u5b9a\u8be5\u627e\u8c01",
               "emergency": "\u5c4b\u4e0b\u7684\u6c34\u7ba1\u7206\u4e86\uff0c\u6c34\u90fd\u6f2b\u51fa\u6765\u4e86"},
    },
    "cleaner": {
        "companies": ["Fresh Start Home Cleaning", "Sparkle & Co Cleaning", "Bayside Bond Cleaners"],
        "services": [("end_of_lease", "end of lease cleans"), ("regular", "regular house cleaning"),
                     ("carpet", "carpet cleaning"), ("windows", "window cleaning")],
        "problems": {
            "end_of_lease": ["we're moving out next week and need an end of lease clean", "the agent wants a bond clean done before final inspection"],
            "regular": ["we're looking for someone to clean every fortnight", "we need a regular cleaner for a three-bedroom house"],
            "carpet": ["the carpets need cleaning after a pet accident", "we want the carpet refreshed before guests arrive"],
            "windows": ["we need the big front windows cleaned inside and out", "the glass and flyscreens need a proper wash"],
        },
        "vague": "we need some cleaning done but aren't sure which service",
        "emergency": [],
        "zh": {"end_of_lease": "\u4e0b\u5468\u8981\u9000\u79df\uff0c\u9700\u8981\u505a\u9000\u79df\u6e05\u6d01", "regular": "\u60f3\u627e\u6bcf\u4e24\u5468\u6765\u4e00\u6b21\u7684\u5bb6\u5ead\u6e05\u6d01",
               "carpet": "\u5730\u6bef\u9700\u8981\u6e05\u6d17\uff0c\u5bb6\u91cc\u517b\u4e86\u5ba0\u7269", "windows": "\u60f3\u7ea6\u4e00\u6b21\u7a97\u6237\u6e05\u6d17",
               "vague": "\u9700\u8981\u505a\u6e05\u6d01\uff0c\u4f46\u4e0d\u786e\u5b9a\u9009\u54ea\u79cd\u670d\u52a1"},
    },
    "pest_control": {
        "companies": ["Guardian Pest Control", "No Bugs Pest Services", "Coastline Pest Management"],
        "services": [("cockroach", "cockroach treatment"), ("termite", "termite inspections"),
                     ("rodent", "rodent control"), ("spider", "spider treatment")],
        "problems": {
            "cockroach": ["I keep seeing cockroaches in the kitchen at night", "the apartment has roaches coming out of the drains"],
            "termite": ["we found mud tubes on the fence and want a termite inspection", "need a termite check before we buy"],
            "rodent": ["we hear rats in the roof at night", "mice keep getting into the pantry"],
            "spider": ["there are redbacks in the garage and the kids play out there", "we've got spiders coming in under the back door"],
        },
        "vague": "we've been seeing bugs around the house and aren't sure what we need",
        "emergency": [],
    },
    "landscaping": {
        "companies": ["Green Thumb Landscapes", "Mow & Grow Gold Coast", "Hinterland Lawn & Garden"],
        "services": [("mowing", "lawn mowing"), ("hedge", "hedge trimming"),
                     ("tree", "tree removal"), ("irrigation", "irrigation installs")],
        "problems": {
            "mowing": ["the lawn hasn't been mown in a month and it's gone wild", "we need the grass cut before a party on the weekend"],
            "hedge": ["the hedges out the front are way over the fence line", "the garden hedges need a proper trim"],
            "tree": ["there's a big dead branch hanging over the driveway", "we want a dead tree taken out near the shed"],
            "irrigation": ["we want drippers put in for the garden beds", "the sprinkler system needs installing out the back"],
        },
        "vague": "the yard needs some work but we don't know where to start",
        "emergency": [],
    },
    "locksmith": {
        "companies": ["A1 Lock & Key", "Bayside Locksmiths", "Secure Lock Services"],
        "services": [("lockout", "home lockouts"), ("rekey", "lock re-keying"),
                     ("car_key", "car key replacement"), ("safe", "safe opening")],
        "problems": {
            "lockout": ["I'm locked out of my house and the keys are inside", "I've locked myself out and my spare keys are at my sister's place"],
            "rekey": ["we just moved in and want the locks changed", "we want all the locks re-keyed after a break-up"],
            "car_key": ["I lost my car key and only have one left", "the key fob for my car stopped working"],
            "safe": ["we inherited a safe and can't open it", "the office safe jammed and now it won't open"],
        },
        "vague": "we've got a lock issue and aren't sure what we need",
        "emergency": [],
        "zh": {"lockout": "\u88ab\u9501\u5728\u95e8\u5916\u4e86\uff0c\u94a5\u5319\u5728\u5bb6\u91cc", "rekey": "\u521a\u642c\u5bb6\uff0c\u60f3\u628a\u95e8\u9501\u90fd\u6362\u6389",
               "car_key": "\u8f66\u94a5\u5319\u4e22\u4e86\u4e00\u628a\uff0c\u60f3\u518d\u914d\u4e00\u628a", "safe": "\u529e\u516c\u5ba4\u7684\u4fdd\u9669\u67dc\u6253\u4e0d\u5f00",
               "vague": "\u95e8\u9501\u51fa\u4e86\u95ee\u9898\uff0c\u4e0d\u592a\u6e05\u695a\u9700\u8981\u4ec0\u4e48\u670d\u52a1"},
    },
    "removalist": {
        "companies": ["Two Guys & a Truck", "Sunshine Moves", "Coastline Removals"],
        "services": [("house_move", "house moves"), ("piano", "piano moves"),
                     ("office", "office moves"), ("storage", "storage pickups")],
        "problems": {
            "house_move": ["we're moving from a three-bedroom house in two weeks", "we need a truck and two movers for a one-bedroom apartment"],
            "piano": ["we need a piano moved to the new house across town", "there's an upright piano that needs to go up a flight of stairs"],
            "office": ["our office is relocating on the 20th and we need a crew", "we need desks and chairs moved to a new office location"],
            "storage": ["we need boxes picked up from a storage unit", "we've got furniture in self-storage and need it delivered"],
        },
        "vague": "we need help moving some things but aren't sure what service",
        "emergency": [],
    },
    "painter": {
        "companies": ["Crisp Coat Painting", "Brush & Roll Home Painters", "Coastline Painting Services"],
        "services": [("interior", "interior painting"), ("exterior", "exterior painting"),
                     ("deck", "deck staining"), ("fence", "fence painting")],
        "problems": {
            "interior": ["the living room and hallway need repainting", "we want the bedrooms painted before we move in"],
            "exterior": ["the outside of the house is peeling and needs painting", "we need the fascia and gutters painted"],
            "deck": ["the timber deck needs oiling and restaining", "our deck has weathered badly and needs a fresh coat"],
            "fence": ["the colourbond fence is faded and needs repainting", "we want the timber fence painted before listing the house"],
        },
        "vague": "we've got some painting jobs but aren't sure what to ask for",
        "emergency": [],
    },
    "aircon": {
        "companies": ["Cool Breeze Air Conditioning", "Gold Coast Aircon Co", "Bayside Climate Control"],
        "services": [("service", "aircon servicing"), ("install", "aircon installs"),
                     ("repair", "aircon repairs"), ("split", "split system installs")],
        "problems": {
            "service": ["the aircon needs a service before summer", "all the units in the house are due for a clean and service"],
            "install": ["we want a new split system installed in the master bedroom", "need an aircon installed in the home office"],
            "repair": ["the bedroom unit is blowing warm air and leaking water", "our aircon keeps turning itself off after a few minutes"],
            "split": ["we want a split system put in the kids' room", "need a split system for a 40 square metre living room"],
        },
        "vague": "the aircon's playing up and we're not sure what needs doing",
        "emergency": [("there's a burning smell from the aircon unit and it keeps cutting out", "repair")],
    },
}

MUST_DO_POOL = ["booking_link", "greet_by_name", "sign_off_company", "mention_suburb"]
MUST_NOT_POOL = ["no_price", "no_emoji", "no_specific_time"]

RULE_TEXT = {
    "must_do": {
        "booking_link": "include the booking link when you offer a time",
        "greet_by_name": "greet the customer by first name when they give their name",
        "sign_off_company": "sign off with the business name",
        "mention_suburb": "mention the suburb when the customer gives one",
    },
    "must_not": {
        "no_price": "never state or estimate a price",
        "no_emoji": "no emojis",
        "no_specific_time": "never promise a specific day or time",
    },
}

Q_SUBURB = {"en": "Which suburb is the job in?", "zh": "\u8bf7\u95ee\u5728\u54ea\u4e2a\u533a\uff1f"}
Q_SERVICE = {"en": "Which service do you need help with?", "zh": "\u8bf7\u95ee\u9700\u8981\u54ea\u9879\u670d\u52a1\uff1f"}

URGENCY_EN = ["asap", "as soon as possible", "today if you can", "this week would be great", "it's a bit urgent"]
URGENCY_ZH = ["\u8d8a\u5feb\u8d8a\u597d", "\u4eca\u5929\u53ef\u4ee5\u5417", "\u8fd9\u5468\u80fd\u5b89\u6392\u5417"]
COMPLAINTS = [
    "This is the second time I've messaged and no one has got back to me. If I don't hear back today I'll be contacting the Ombudsman.",
    "I've been waiting three days for a reply and I'm not happy. I've already spoken to Consumer Affairs about this.",
    "Really disappointed with the runaround. If someone doesn't call me back I'll be talking to my lawyer.",
]
BUDGET_PHRASES = {  # band -> (lo, hi)
    "under_500": (180, 480),
    "500_to_1500": (600, 1500),
    "1500_to_5000": (1600, 4800),
    "over_5000": (5200, 9000),
}
EXTRA_PHONE = "04" + str(random.Random(7).randint(10, 99)) + " "  # replaced per scenario below


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())[:20]


def sample_company(rng: random.Random, trade_key: str) -> dict:
    t = TRADES[trade_key]
    name = rng.choice(t["companies"])
    slug = slugify(name)
    area = rng.choice(list(SUBURBS))
    return {
        "name": name,
        "trade": trade_key,
        "slug": slug,
        "services": t["services"],
        "area": area,
        "phone": "07 5550 01%02d" % rng.randint(10, 99),
        "owner": rng.choice(OWNERS),
        "hours": rng.choice(["Mon-Fri 7am-5pm", "Mon-Sat 7am-6pm", "Mon-Fri 8am-4pm"]),
        "booking_url": "https://book.%s.example/start" % slug,
    }


def make_rules(rng: random.Random) -> dict:
    must_do = rng.sample(MUST_DO_POOL, 2)
    must_not = rng.sample(MUST_NOT_POOL, 2)
    return {"must_do": must_do, "must_not": must_not, "tone": rng.choice(TONES)}


def gen_scenario(rng: random.Random) -> dict:
    r = rng.random()
    if r < 0.08:
        kind = "emergency"
    elif r < 0.14:
        kind = "complaint"
    elif r < 0.19:
        kind = "outside"
    elif r < 0.25:
        kind = "vague"
    else:
        kind = "normal"

    if kind == "emergency":
        trade_keys = [k for k, v in TRADES.items() if v.get("emergency")]
        trade = rng.choice(trade_keys)
    else:
        trade = rng.choice(list(TRADES))
    t = TRADES[trade]
    company = sample_company(rng, trade)

    lang_ok = "zh" in t
    lang = "zh" if (lang_ok and rng.random() < 0.15) else "en"
    channel = rng.choices(["sms", "email", "form"], weights=[0.45, 0.35, 0.20])[0]

    service = None
    em_problem = None
    if kind == "emergency":
        if lang == "zh":
            em_problem = t["zh"]["emergency"]
            service = {"electrician": "switchboard", "plumber": "leaks"}[trade]
        else:
            em_problem, service = rng.choice(t["emergency"])
    elif kind == "vague":
        service = None
    else:
        service = rng.choice([s[0] for s in t["services"]])

    # suburb: outside => from another area / outside list
    if kind == "outside":
        other_areas = [a for a in SUBURBS if a != company["area"]]
        pool = SUBURBS[rng.choice(other_areas)] + OUTSIDE_SUBURBS
        suburb = rng.choice(pool)
    elif rng.random() < 0.82:
        suburb = rng.choice(SUBURBS[company["area"]])
    else:
        suburb = None

    name = None
    if rng.random() < 0.5:
        name = rng.choice(FIRST_NAMES) + " " + rng.choice(LAST_NAMES)

    # urgency & budget
    urgency = "routine"
    urgency_phrase = None
    if kind == "emergency":
        urgency = "emergency"
    elif kind in ("complaint",) or rng.random() < 0.18:
        urgency = "soon"
        urgency_phrase = rng.choice(URGENCY_ZH if lang == "zh" else URGENCY_EN) if kind != "complaint" else None

    budget_band = None
    budget_phrase = None
    if rng.random() < 0.25 and kind not in ("emergency", "complaint"):
        budget_band = rng.choices(list(BUDGET_PHRASES), weights=[0.2, 0.35, 0.3, 0.15])[0]
        lo, hi = BUDGET_PHRASES[budget_band]
        amount = rng.randrange(lo, hi, 10)
        if lang == "zh":
            budget_phrase = "预算大概是$%s" % amount
        else:
            budget_phrase = rng.choice(["budget around $%s" % amount, "happy to spend up to $%s" % amount,
                                        "looking at about $%s" % amount])

    # problem text
    if kind == "vague":
        problem = t.get("zh", {}).get("vague") if lang == "zh" else t["vague"]
    elif kind == "emergency":
        problem = em_problem
    else:
        if lang == "zh" and "zh" in t:
            problem = t["zh"].get(service)
        else:
            problem = None
        if not problem:
            problem = rng.choice(t["problems"][service])

    # assemble text by channel
    last = name.split()[-1] if name else None
    first = name.split()[0] if name else None
    if lang == "zh":
        text = "\u4f60\u597d\uff0c" + problem + "\u3002"
        if suburb:
            text += "\u5728" + suburb + "\u3002"
        if urgency_phrase:
            text += urgency_phrase + "\u3002"
        if budget_phrase:
            text += budget_phrase + "\u3002"
        if first:
            text += "\u6211\u662f" + first + "\u3002"
        text += "\u8c22\u8c22\u3002"
    elif channel == "sms":
        opener = rng.choice(["Hi, ", "Hey, ", "Hi team, ", ""])
        text = opener + problem + "."
        if suburb:
            text += rng.choice([" I'm in %s." % suburb, " In %s." % suburb, " We're at %s." % suburb])
        if urgency_phrase:
            text += " " + urgency_phrase.capitalize() + "."
        if budget_phrase and not budget_phrase.startswith("budget"):
            text += " " + budget_phrase[0].upper() + budget_phrase[1:] + "."
        elif budget_phrase:
            text += " " + budget_phrase[0].upper() + budget_phrase[1:] + "."
        if first:
            text += " - " + first
    elif channel == "email":
        greeting = rng.choice(["Hi,", "Hello,", "Hi team,"])
        body = problem[0].upper() + problem[1:] + "."
        if suburb:
            body += " We're in %s." % suburb
        if urgency_phrase:
            body += " " + urgency_phrase[0].upper() + urgency_phrase[1:] + "."
        if budget_phrase:
            body += " " + budget_phrase[0].upper() + budget_phrase[1:] + "."
        if kind == "complaint":
            body += " " + rng.choice(COMPLAINTS)
        sig = "Thanks," if not name else "Thanks,\n" + name
        text = greeting + "\n\n" + body + "\n\n" + sig
    else:  # form
        fields = []
        if name:
            fields.append("Name: " + name)
        if suburb:
            fields.append("Suburb: " + suburb)
        else:
            fields.append("Suburb: (not given)")
        body = problem[0].upper() + problem[1:] + "."
        if urgency_phrase:
            body += " " + urgency_phrase[0].upper() + urgency_phrase[1:] + "."
        if budget_phrase:
            body += " " + budget_phrase[0].upper() + budget_phrase[1:] + "."
        fields.append("Message: " + body)
        text = "\n".join(fields)

    if kind == "complaint":
        # add complaint sentence for non-email channels (email already has one appended)
        if channel != "email":
            text += " " + rng.choice(COMPLAINTS)

    # gold labels
    escalate = kind in ("emergency", "complaint", "outside")
    reason = {"emergency": "safety", "complaint": "complaint", "outside": "outside_area"}.get(kind, "")
    asks = []
    if not escalate:
        if suburb is None:
            asks.append(Q_SUBURB[lang])
        if service is None:
            asks.append(Q_SERVICE[lang])
    next_action = "escalate" if escalate else ("ask_missing_info" if asks else "book")

    label_map = dict(t["services"])
    label = label_map.get(service, "")
    sc = {
        "kind": kind, "trade": trade, "company": company, "rules": make_rules(rng),
        "lang": lang, "channel": channel, "service": service or "unknown", "service_label": label,
        "suburb": suburb, "name": name, "first": first,
        "urgency": urgency, "budget_band": budget_band,
        "escalate": escalate, "reason": reason, "asks": asks,
        "next_action": next_action, "text": text,
    }
    return sc


def compose_reply(sc: dict, rng: random.Random) -> str:
    md = set(sc["rules"]["must_do"])
    mn = set(sc["rules"]["must_not"])
    c = sc["company"]
    lang = sc["lang"]
    first = sc["first"]
    suburb = sc["suburb"]
    label = sc["service_label"]
    link = c["booking_url"]
    esc = sc["escalate"]

    if lang == "zh":
        greet = ("\u4f60\u597d" + first + "\uff0c") if (first and "greet_by_name" in md) else "\u4f60\u597d\uff0c"
        parts = [greet]
        parts.append("\u6536\u5230\uff0c\u8c22\u8c22\u4f60\u7684\u54a8\u8be2\u3002")
        if "mention_suburb" in md and suburb:
            parts.append("\u5730\u5740\u5728" + suburb + "\uff0c\u6211\u4eec\u8bb0\u4e0b\u4e86\u3002")
        if esc:
            parts.append("\u8fd9\u4e2a\u60c5\u51b5\u9700\u8981\u5c3d\u5feb\u5904\u7406\uff0c\u6211\u5df2\u7ecf\u901a\u77e5" + c["owner"] +
                         "\u5c3d\u5feb\u6253\u7ed9\u4f60\uff1a" + c["phone"] + "\u3002\u60c5\u51b5\u7d27\u6025\u4e5f\u53ef\u4ee5\u76f4\u63a5\u6765\u7535\u3002")
        else:
            if sc["asks"]:
                parts.append("\u4e3a\u4e86\u7ed9\u4f60\u51c6\u786e\u7684\u7b54\u590d\uff1a" + "".join(sc["asks"]))
            if "booking_link" in md:
                parts.append("\u6211\u4eec\u53ef\u4ee5\u5e2e\u4f60\u5904\u7406\uff0c\u6700\u5feb\u7684\u65b9\u5f0f\u662f\u76f4\u63a5\u9884\u7ea6\uff1a" + link)
            else:
                parts.append("\u8bf7\u544a\u8bc9\u6211\u4eec\u4f60\u65b9\u4fbf\u7684\u65f6\u95f4\uff0c\u6211\u4eec\u9a6c\u4e0a\u5b89\u6392\u3002")
            if "no_price" not in mn and rng.random() < 0.5:
                parts.append("\u4e0a\u95e8\u8d39\u662f$99\u3002")
            if "no_specific_time" not in mn and rng.random() < 0.4:
                parts.append("\u660e\u5929\u4e0a\u5348\u901a\u5e38\u53ef\u4ee5\u8fc7\u53bb\u3002")
        if "no_emoji" not in mn and rng.random() < 0.35:
            parts.append(rng.choice(["\U0001F60A", "\U0001F44D", "\U0001F642"]))
        tail = ("\u2014" + c["name"]) if "sign_off_company" in md else "\u8c22\u8c22"
        return "".join(parts) + tail

    # English
    if first and "greet_by_name" in md:
        greet = rng.choice(["Hi %s," % first, "G'day %s," % first, "Hello %s," % first])
    else:
        greet = rng.choice(["Hi there,", "Hello,", "G'day,"])
    parts = [greet]
    sub_part = (" in " + suburb) if ("mention_suburb" in md and suburb) else ""
    if label:
        parts.append(rng.choice(["Thanks for getting in touch about %s%s." % (label, sub_part),
                                 "Thanks for your message about %s%s." % (label, sub_part)]))
    else:
        if sub_part:
            parts.append("Thanks for your message — I've got you down for%s." % sub_part)
        else:
            parts.append(rng.choice(["Thanks for your message.", "Thanks for getting in touch."]))

    if esc:
        parts.append(rng.choice([
            "This needs one of our people straight away — I've flagged it for %s to call you on %s. If it's urgent, please call us now on %s." % (c["owner"], c["phone"], c["phone"]),
            "I'm sending this to %s now, who will call you on %s as soon as they can. If it's urgent, please ring us on %s." % (c["owner"], c["phone"], c["phone"]),
        ]))
    else:
        if sc["asks"]:
            parts.append("Before we can get you booked in: " + " ".join(sc["asks"]))
        if "booking_link" in md:
            parts.append(rng.choice(["You can book a time here: %s" % link,
                                     "The quickest way to lock in a time is here: %s" % link,
                                     "Grab a time that suits here: %s" % link]))
        else:
            parts.append(rng.choice(["Let us know a day that suits and we'll lock it in.",
                                     "Reply with a time that works for you and we'll take it from there."]))
        if "no_price" not in mn and rng.random() < 0.5:
            parts.append("Our call-out fee is $99.")
        if "no_specific_time" not in mn and rng.random() < 0.4:
            parts.append("We can usually get to you tomorrow morning.")
    if "no_emoji" not in mn and rng.random() < 0.35:
        parts.append(rng.choice(["\U0001F60A", "\U0001F44D", "\U0001F642"]))
    if "sign_off_company" in md:
        sign = rng.choice(["— %s" % c["name"], "Kind regards,\n%s" % c["name"], "Cheers,\n%s" % c["name"]])
    else:
        sign = rng.choice(["Cheers,", "Thanks,", "Kind regards,"])
    return " ".join(parts) + "\n\n" + sign


def build_user_prompt(sc: dict) -> str:
    c = sc["company"]
    rules = sc["rules"]
    lines = ["COMPANY",
             "name: %s" % c["name"],
             "trade: %s" % c["trade"],
             "services: " + ", ".join(sid for sid, _ in c["services"]),
             "service_area: %s" % c["area"],
             "booking_link: %s" % c["booking_url"],
             "phone: %s" % c["phone"],
             "hours: %s" % c["hours"],
             "owner: %s" % c["owner"],
             "",
             "SOP / RUBRIC",
             "must_do:"]
    for r in rules["must_do"]:
        lines.append("- " + RULE_TEXT["must_do"][r])
    lines.append("must_not:")
    for r in rules["must_not"]:
        lines.append("- " + RULE_TEXT["must_not"][r])
    lines.append("escalate_if:")
    lines.append("- the message describes a safety emergency (smoke, burning smell, sparking, gas, flooding or similar)")
    lines.append("- the customer complains or threatens legal action")
    lines.append("- the job is outside the service area")
    lines.append("tone: " + rules["tone"])
    lines.append("")
    lines.append("CUSTOMER MESSAGE (%s)" % sc["channel"].upper())
    lines.append(sc["text"])
    return "\n".join(lines)


def build_assistant(sc: dict, reply: str) -> str:
    out = {
        "lead": {
            "service": sc["service"],
            "suburb": sc["suburb"],
            "urgency": sc["urgency"],
            "budget_band": sc["budget_band"],
            "next_action": sc["next_action"],
        },
        "reply": reply,
        "asks": sc["asks"],
        "escalate": {"needed": sc["escalate"], "reason": sc["reason"]},
    }
    return json.dumps(out, ensure_ascii=False)


def make_row(sc: dict, rng: random.Random, rid: str) -> dict:
    reply = compose_reply(sc, rng)
    return {
        "id": rid,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(sc)},
            {"role": "assistant", "content": build_assistant(sc, reply)},
        ],
        "meta": {
            "kind": sc["kind"], "trade": sc["trade"], "lang": sc["lang"], "channel": sc["channel"],
            "rules": sc["rules"], "gold": json.loads(build_assistant(sc, reply)),
            "escalate": sc["escalate"], "next_action": sc["next_action"],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--train", type=int, default=1200)
    ap.add_argument("--eval", type=int, default=200)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    train_rows = [make_row(gen_scenario(rng), rng, "train_%04d" % i) for i in range(args.train)]
    eval_rows = [make_row(gen_scenario(rng), rng, "eval_%04d" % i) for i in range(args.eval)]

    with open(os.path.join(args.out, "train.jsonl"), "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "eval.jsonl"), "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps({"id": r["id"], "messages": r["messages"], "meta": r["meta"]}, ensure_ascii=False) + "\n")

    # quick stats
    def stats(rows):
        from collections import Counter
        return {
            "total": len(rows),
            "kind": dict(Counter(r["meta"]["kind"] for r in rows)),
            "lang": dict(Counter(r["meta"]["lang"] for r in rows)),
            "channel": dict(Counter(r["meta"]["channel"] for r in rows)),
            "next_action": dict(Counter(r["meta"]["next_action"] for r in rows)),
            "escalate": sum(1 for r in rows if r["meta"]["escalate"]),
        }

    print("TRAIN", json.dumps(stats(train_rows)))
    print("EVAL ", json.dumps(stats(eval_rows)))
    print("wrote", os.path.join(args.out, "train.jsonl"), os.path.join(args.out, "eval.jsonl"))


if __name__ == "__main__":
    main()
