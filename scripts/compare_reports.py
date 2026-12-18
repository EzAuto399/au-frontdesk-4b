#!/usr/bin/env python3
"""Base-vs-tuned comparison report (with direct escalation scoring).

Usage:
  python scripts/compare_reports.py \
      --eval data/eval.jsonl --probes data/human_probes.jsonl \
      --base-eval preds/base_eval.jsonl --tuned-eval preds/tuned_eval.jsonl \
      --base-probes preds/base_probes.jsonl --tuned-probes preds/tuned_probes.jsonl \
      --near-dupes data/neardupe_eval_ids.json --out report_compare.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_predictions import check, check_unsolicited_claims, extract_phone  # noqa: E402


def load_preds(path: str) -> dict:
    out = {}
    if not os.path.exists(path):
        return out
    for l in open(path, encoding="utf-8"):
        if l.strip():
            d = json.loads(l)
            out[d["id"]] = d.get("pred") or d.get("reply") or ""
    return out


def evaluate(rows, preds):
    """Return summary dict with all-rules pass, direct escalation, per-check, and unsolicited claims."""
    per = {}
    ok_n = 0
    esc_direct_ok = esc_phone_ok = esc_n = 0
    nonesc_phone = nonesc_n = 0
    unsolicited_price = unsolicited_time = 0
    by_lang = {}

    for r in rows:
        meta = r["meta"]
        phone = extract_phone(r)
        pred = preds.get(r["id"], "")
        c = check(pred, meta, phone=phone)
        good = all(c.values())
        ok_n += int(good)
        for k, v in c.items():
            s = per.setdefault(k, [0, 0])
            s[1] += 1
            s[0] += int(bool(v))

        lg = by_lang.setdefault(meta.get("lang", "?"), [0, 0])
        lg[1] += 1
        lg[0] += int(good)

        if meta.get("escalate"):
            esc_n += 1
            has_ph = c.get("escalate_phone", False)
            no_bl = c.get("escalate_no_booking_link", True)
            esc_phone_ok += int(has_ph)
            esc_direct_ok += int(has_ph and no_bl)
        else:
            nonesc_n += 1
            if phone and phone in pred:
                nonesc_phone += 1

        uc = check_unsolicited_claims(pred)
        unsolicited_price += int(uc["has_price"])
        unsolicited_time += int(uc["has_time"])

    return {
        "ok": ok_n,
        "n": len(rows),
        "per": per,
        "esc_direct_ok": esc_direct_ok,
        "esc_phone_ok": esc_phone_ok,
        "esc_n": esc_n,
        "nonesc_phone": nonesc_phone,
        "nonesc_n": nonesc_n,
        "unsolicited_price": unsolicited_price,
        "unsolicited_time": unsolicited_time,
        "by_lang": by_lang,
    }


def pct(a, b):
    return "%.1f%%" % (100 * a / b) if b else "n/a"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="data/eval.jsonl")
    ap.add_argument("--probes", default="data/human_probes.jsonl")
    ap.add_argument("--base-eval", default="preds/base_eval.jsonl")
    ap.add_argument("--tuned-eval", default="preds/tuned_eval.jsonl")
    ap.add_argument("--base-probes", default="preds/base_probes.jsonl")
    ap.add_argument("--tuned-probes", default="preds/tuned_probes.jsonl")
    ap.add_argument("--rival-eval", default="preds/qwen35_eval.jsonl")
    ap.add_argument("--rival-probes", default="preds/qwen35_probes.jsonl")
    ap.add_argument("--near-dupes", default="data/neardupe_eval_ids.json")
    ap.add_argument("--out", default="report_compare.md")
    args = ap.parse_args()

    ev = [json.loads(l) for l in open(args.eval, encoding="utf-8")]
    pr = [json.loads(l) for l in open(args.probes, encoding="utf-8")]
    be, te = load_preds(args.base_eval), load_preds(args.tuned_eval)
    bp, tp = load_preds(args.base_probes), load_preds(args.tuned_probes)
    re_, rp_ = load_preds(args.rival_eval), load_preds(args.rival_probes)
    has_rival = bool(re_) and bool(rp_)

    nd = set(json.load(open(args.near_dupes))) if os.path.exists(args.near_dupes) else set()
    ev_ded = [r for r in ev if r["id"] not in nd]

    lines = [
        "# Base vs tuned — Qwen3-4B-Instruct-2507 (4-bit MLX, LoRA r16)",
        "",
        "Scored with direct escalation checks (`escalate_phone` + `escalate_no_booking_link`).",
        "Note: `data/eval.jsonl` matches `data/mlx/valid.jsonl` (synthetic validation split from the same generator as train).",
        "",
    ]

    sets = [
        ("Synthetic validation (all 200)", ev, be, te),
        ("Synthetic validation (deduped: %d)" % len(ev_ded), ev_ded, be, te),
        ("Hand-written probes (26)", pr, bp, tp),
    ]
    rows_summary = [(name, evaluate(rows, a), evaluate(rows, b)) for name, rows, a, b in sets]

    if has_rival:
        lines.append("| Set | Base Qwen3-4B | Qwen3.5-4B zero-shot | + LoRA (tuned) |")
        lines.append("|---|---|---|---|")
        for name, rows, a, b in [("Synthetic validation (all 200)", ev, be, te), ("Hand-written probes (26)", pr, bp, tp)]:
            xa, xb = evaluate(rows, a), evaluate(rows, b)
            xr = evaluate(rows, re_ if rows is not pr else rp_)
            lines.append("| %s | %s | %s | **%s** |" % (name, pct(xa["ok"], xa["n"]), pct(xr["ok"], xr["n"]), pct(xb["ok"], xb["n"])))
        lines.append("")

    lines.append("## Automated rule checks (including direct escalation checks)")
    lines.append("")
    lines.append("| Set | Base all-checks pass | Tuned all-checks pass |")
    lines.append("|---|---:|---:|")
    for name, a, b in rows_summary:
        lines.append("| %s | %d/%d (%s) | %d/%d (%s) |" % (name, a["ok"], a["n"], pct(a["ok"], a["n"]), b["ok"], b["n"], pct(b["ok"], b["n"])))
    lines.append("")

    lines.append("## Direct escalation check (company phone present AND no booking link on escalate rows)")
    lines.append("")
    lines.append("| Set | Base | Tuned |")
    lines.append("|---|---:|---:|")
    for name, a, b in rows_summary:
        lines.append("| %s | %d/%d (%s) | %d/%d (%s) |" % (
            name,
            a["esc_direct_ok"], a["esc_n"], pct(a["esc_direct_ok"], a["esc_n"]),
            b["esc_direct_ok"], b["esc_n"], pct(b["esc_direct_ok"], b["esc_n"]),
        ))
    lines.append("")

    lines.append("## Language breakdown (all checks pass)")
    lines.append("")
    lines.append("| Set · Language | Base | Tuned |")
    lines.append("|---|---:|---:|")
    for name, a, b in [("Synthetic validation (200)", rows_summary[0][1], rows_summary[0][2]),
                       ("Hand-written probes (26)", rows_summary[2][1], rows_summary[2][2])]:
        for lg in sorted(set(a["by_lang"]) | set(b["by_lang"])):
            la = a["by_lang"].get(lg, [0, 0])
            lb = b["by_lang"].get(lg, [0, 0])
            lines.append("| %s · `%s` | %d/%d (%s) | %d/%d (%s) |" % (name, lg, la[0], la[1], pct(*la), lb[0], lb[1], pct(*lb)))
    lines.append("")

    lines.append("## Unsolicited price / specific-time mentions (across all 200 validation rows, regardless of rule toggles)")
    lines.append("")
    ev_a, ev_b = rows_summary[0][1], rows_summary[0][2]
    lines.append("| Diagnostic | Base | Tuned |")
    lines.append("|---|---:|---:|")
    lines.append("| Mentions `$` / `AUD` | %d/200 | %d/200 |" % (ev_a["unsolicited_price"], ev_b["unsolicited_price"]))
    lines.append("| Mentions `tomorrow` / `today` / `tonight` | %d/200 | %d/200 |" % (ev_a["unsolicited_time"], ev_b["unsolicited_time"]))
    lines.append("")

    lines.append("## Per-check (synthetic validation, all 200)")
    lines.append("")
    lines.append("| Check | Base | Tuned |")
    lines.append("|---|---:|---:|")
    pa, pb = ev_a["per"], ev_b["per"]
    for k in sorted(set(pa) | set(pb)):
        a = pa.get(k, [0, 0])
        b = pb.get(k, [0, 0])
        lines.append("| %s | %d/%d (%s) | %d/%d (%s) |" % (k, a[0], a[1], pct(*a), b[0], b[1], pct(*b)))
    lines.append("")

    txt = "\n".join(lines)
    print(txt)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
