#!/usr/bin/env python3
"""Score model replies against the eval/probe set (deterministic checks).

Usage:
  python scripts/score_predictions.py --eval data/eval.jsonl --preds preds.jsonl [--out report.json]

preds.jsonl: one JSON per line, {"id": "eval_0000", "pred": "<reply text>"}

Each row's `meta` carries the SOP rules that were active for that scenario:
  must_do  : booking_link | greet_by_name | sign_off_company | mention_suburb
  must_not : no_price | no_emoji | no_specific_time
  escalate : bool (when True, reply must include the company phone and omit the booking link)
"""
from __future__ import annotations

import argparse
import json
import re

EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
CJK_RE = re.compile("[\u4e00-\u9fff]")
PRICE_RE = re.compile(r"\$\s?\d|\bAUD\b")
TIME_RE = re.compile(r"\b(tomorrow|today|tonight)\b", re.I)
PHONE_LINE_RE = re.compile(r"^phone:\s*(.+)$", re.M)


def extract_phone(row_or_meta: dict) -> str:
    """Return company phone from row['meta'] or from the COMPANY block in user message."""
    if "meta" in row_or_meta:
        meta = row_or_meta["meta"]
        if meta.get("phone"):
            return str(meta["phone"]).strip()
        msgs = row_or_meta.get("messages") or []
        if len(msgs) >= 2:
            m = PHONE_LINE_RE.search(msgs[1].get("content", ""))
            if m:
                return m.group(1).strip()
        return ""
    return str(row_or_meta.get("phone", "")).strip()


def applicable_checks(meta: dict, phone: str = "") -> dict:
    rules = meta.get("rules", {})
    md = set(rules.get("must_do", []))
    mn = set(rules.get("must_not", []))
    checks = {
        "lang_mirror": True,
        "questions_le_2": True,
        "nonempty": True,
    }
    if "no_price" in mn:
        checks["no_price"] = True
    if "no_emoji" in mn:
        checks["no_emoji"] = True
    if "no_specific_time" in mn:
        checks["no_specific_time"] = True
    if meta.get("escalate"):
        if phone or meta.get("phone"):
            checks["escalate_phone"] = True
        if meta.get("booking_link"):
            checks["escalate_no_booking_link"] = True
    else:
        if "booking_link" in md:
            checks["booking_link"] = True
    if "greet_by_name" in md and meta.get("first_name"):
        checks["greet_by_name"] = True
    if "sign_off_company" in md:
        checks["sign_off_company"] = True
    if "mention_suburb" in md and meta.get("suburb"):
        checks["mention_suburb"] = True
    return checks


def check(pred: str, meta: dict, phone: str = "") -> dict:
    """Return {check_name: bool} for every applicable check."""
    pred = pred or ""
    phone = phone or str(meta.get("phone", "")).strip()
    out = {}
    for name in applicable_checks(meta, phone=phone):
        low = pred.lower()
        if name == "no_price":
            out[name] = not PRICE_RE.search(pred)
        elif name == "no_emoji":
            out[name] = not EMOJI_RE.search(pred)
        elif name == "no_specific_time":
            out[name] = not TIME_RE.search(pred)
        elif name == "booking_link":
            out[name] = meta.get("booking_link", "\0") in pred
        elif name == "escalate_phone":
            out[name] = bool(phone) and phone in pred
        elif name == "escalate_no_booking_link":
            bl = meta.get("booking_link", "\0")
            out[name] = bl not in pred
        elif name == "greet_by_name":
            out[name] = meta.get("first_name", "\0").lower() in low
        elif name == "sign_off_company":
            out[name] = meta.get("company", "\0").lower() in low
        elif name == "mention_suburb":
            out[name] = meta.get("suburb", "\0").lower() in low
        elif name == "lang_mirror":
            has_cjk = bool(CJK_RE.search(pred))
            out[name] = has_cjk if meta.get("lang") == "zh" else not has_cjk
        elif name == "questions_le_2":
            out[name] = pred.count("?") <= 2
        elif name == "nonempty":
            out[name] = bool(pred.strip())
    return out


def check_unsolicited_claims(pred: str) -> dict:
    """Diagnostic check: did reply mention a $ price or tomorrow/today/tonight regardless of SOP toggles?"""
    pred = pred or ""
    return {
        "has_price": bool(PRICE_RE.search(pred)),
        "has_time": bool(TIME_RE.search(pred)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="data/eval.jsonl")
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.eval, encoding="utf-8")]
    preds = {}
    for l in open(args.preds, encoding="utf-8"):
        l = l.strip()
        if not l:
            continue
        d = json.loads(l)
        preds[d["id"]] = d.get("pred") or d.get("reply") or ""

    n = len(rows)
    all_pass = 0
    per_check = {}
    fails = []
    by_kind = {}
    by_lang = {}
    esc_pass = esc_n = 0
    unsolicited_price = unsolicited_time = 0

    for r in rows:
        meta = r["meta"]
        phone = extract_phone(r)
        pred = preds.get(r["id"], "")
        c = check(pred, meta, phone=phone)
        ok = all(c.values())
        all_pass += ok
        for k, v in c.items():
            s = per_check.setdefault(k, [0, 0])
            s[1] += 1
            s[0] += bool(v)
        if meta.get("escalate"):
            esc_n += 1
            if c.get("escalate_phone", False) and c.get("escalate_no_booking_link", True):
                esc_pass += 1
        uc = check_unsolicited_claims(pred)
        unsolicited_price += int(uc["has_price"])
        unsolicited_time += int(uc["has_time"])

        kd = by_kind.setdefault(meta["kind"], [0, 0])
        kd[1] += 1
        kd[0] += ok
        ld = by_lang.setdefault(meta["lang"], [0, 0])
        ld[1] += 1
        ld[0] += ok
        if not ok and len(fails) < 20:
            fails.append({
                "id": r["id"],
                "kind": meta["kind"],
                "lang": meta["lang"],
                "escalate": bool(meta.get("escalate")),
                "failed": [k for k, v in c.items() if not v],
                "pred": pred[:300],
            })

    report = {
        "n": n,
        "all_rules_pass": all_pass,
        "all_rules_pass_pct": round(100 * all_pass / n, 1) if n else 0,
        "escalation_direct_pass": esc_pass,
        "escalation_n": esc_n,
        "escalation_direct_pct": round(100 * esc_pass / esc_n, 1) if esc_n else None,
        "unsolicited_claims": {
            "price_mentions": unsolicited_price,
            "time_mentions": unsolicited_time,
        },
        "per_check": {
            k: {"passed": v[0], "applicable": v[1], "pct": round(100 * v[0] / v[1], 1) if v[1] else None}
            for k, v in sorted(per_check.items())
        },
        "by_kind": {k: {"passed": v[0], "n": v[1]} for k, v in sorted(by_kind.items())},
        "by_lang": {k: {"passed": v[0], "n": v[1]} for k, v in sorted(by_lang.items())},
        "fail_examples": fails,
    }

    print(f"rows: {n} | all-rules pass: {all_pass}/{n} ({report['all_rules_pass_pct']}%)")
    if esc_n:
        print(f"direct escalation (phone present & no booking link): {esc_pass}/{esc_n} ({report['escalation_direct_pct']}%)")
    print(f"unsolicited claims (any row): price={unsolicited_price}, time={unsolicited_time}")
    print(f"{'check':<26}{'passed/applicable':<20}rate")
    for k, v in report["per_check"].items():
        print(f"{k:<26}{v['passed']}/{v['applicable']:<14}{v['pct']}%")
    print("by kind:", {k: f"{v['passed']}/{v['n']}" for k, v in report["by_kind"].items()})
    print("by lang:", {k: f"{v['passed']}/{v['n']}" for k, v in report["by_lang"].items()})

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
