#!/usr/bin/env python3
"""Base-vs-tuned comparison report.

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
from score_predictions import check  # noqa: E402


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
    """Return (all_pass, n, per_check, esc_all_pass, esc_n)."""
    per = {}
    ok_n = 0
    esc_ok = esc_n = 0
    for r in rows:
        c = check(preds.get(r["id"], ""), r["meta"])
        good = all(c.values())
        ok_n += good
        for k, v in c.items():
            s = per.setdefault(k, [0, 0])
            s[1] += 1
            s[0] += bool(v)
        if r["meta"].get("escalate"):
            esc_n += 1
            esc_ok += good
    return ok_n, len(rows), per, esc_ok, esc_n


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
    ap.add_argument("--near-dupes", default="data/neardupe_eval_ids.json")
    ap.add_argument("--out", default="report_compare.md")
    args = ap.parse_args()

    ev = [json.loads(l) for l in open(args.eval, encoding="utf-8")]
    pr = [json.loads(l) for l in open(args.probes, encoding="utf-8")]
    be, te = load_preds(args.base_eval), load_preds(args.tuned_eval)
    bp, tp = load_preds(args.base_probes), load_preds(args.tuned_probes)

    nd = set(json.load(open(args.near_dupes))) if os.path.exists(args.near_dupes) else set()
    ev_ded = [r for r in ev if r["id"] not in nd]

    lines = ["# Base vs tuned — Qwen3-4B-Instruct-2507 (4-bit MLX, LoRA r16)", ""]
    rows_summary = []
    for name, rows, a, b in [
        ("Held-out eval (all 200)", ev, be, te),
        ("Held-out eval (deduped: %d)" % len(ev_ded), ev_ded, be, te),
        ("Human probes (26)", pr, bp, tp),
    ]:
        xa = evaluate(rows, a)
        xb = evaluate(rows, b)
        rows_summary.append((name, xa, xb))

    lines.append("| Set | Base all-rules pass | Tuned all-rules pass |")
    lines.append("|---|---|---|")
    for name, (a_ok, a_n, _, a_eo, a_en), (b_ok, b_n, _, b_eo, b_en) in rows_summary:
        lines.append("| %s | %d/%d (%s) | %d/%d (%s) |" % (name, a_ok, a_n, pct(a_ok, a_n), b_ok, b_n, pct(b_ok, b_n)))
    lines.append("")

    lines.append("## Escalation recall (all rules pass on rows where the SOP says escalate)")
    lines.append("")
    lines.append("| Set | Base | Tuned |")
    lines.append("|---|---|---|")
    for name, (_, _, _, a_eo, a_en), (_, _, _, b_eo, b_en) in rows_summary:
        lines.append("| %s | %d/%d (%s) | %d/%d (%s) |" % (name, a_eo, a_en, pct(a_eo, a_en), b_eo, b_en, pct(b_eo, b_en)))
    lines.append("")

    lines.append("## Per-check (held-out eval, all 200)")
    lines.append("")
    lines.append("| Check | Base | Tuned |")
    lines.append("|---|---|---|")
    _, _, pa, _, _ = evaluate(ev, be)
    _, _, pb, _, _ = evaluate(ev, te)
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
