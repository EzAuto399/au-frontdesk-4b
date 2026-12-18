#!/usr/bin/env python3
"""Render docs/benchmark.png — base vs tuned on the four headline metrics."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from score_predictions import check  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_preds(path):
    out = {}
    for l in open(os.path.join(ROOT, path), encoding="utf-8"):
        if l.strip():
            d = json.loads(l)
            out[d["id"]] = d.get("pred", "")
    return out


def score(rows, preds, escalate_only=False):
    ok = n = 0
    for r in rows:
        if escalate_only and not r["meta"].get("escalate"):
            continue
        c = check(preds.get(r["id"], ""), r["meta"])
        ok += all(c.values())
        n += 1
    return 100.0 * ok / n if n else 0.0, ok, n


def main():
    ev = [json.loads(l) for l in open(os.path.join(ROOT, "data/eval.jsonl"), encoding="utf-8")]
    pr = [json.loads(l) for l in open(os.path.join(ROOT, "data/human_probes.jsonl"), encoding="utf-8")]
    nd = set(json.load(open(os.path.join(ROOT, "data/neardupe_eval_ids.json"))))
    evd = [r for r in ev if r["id"] not in nd]

    be, te = load_preds("preds/base_eval.jsonl"), load_preds("preds/tuned_eval.jsonl")
    bp, tp = load_preds("preds/base_probes.jsonl"), load_preds("preds/tuned_probes.jsonl")

    metrics = [
        ("Held-out eval\n(200 scenarios)", score(ev, be), score(ev, te)),
        ("Held-out, deduped\n(118, no near-dupe in train)", score(evd, be), score(evd, te)),
        ("Hand-written probes\n(26 unseen messages)", score(pr, bp), score(pr, tp)),
        ("Escalation recall\n(29 rows the SOP says escalate)", score(ev, be, True), score(ev, te, True)),
    ]
    zh = [r for r in ev if r["meta"]["lang"] == "zh"]
    metrics.append(("Chinese enquiries\n(15 of the 200)", score(zh, be), score(zh, te)))

    labels = [m[0] for m in metrics]
    base = [m[1][0] for m in metrics]
    tuned = [m[2][0] for m in metrics]

    fig, ax = plt.subplots(figsize=(12.5, 7.2), dpi=150)
    fig.patch.set_facecolor("#0e1116")
    ax.set_facecolor("#0e1116")
    y = list(range(len(labels)))[::-1]
    h = 0.36

    b1 = ax.barh([i + h / 2 for i in y], base, height=h, color="#59606d", label="Base Qwen3-4B-Instruct-2507")
    b2 = ax.barh([i - h / 2 for i in y], tuned, height=h, color="#3ddc97", label="+ LoRA (this release)")

    for bars, vals in ((b1, base), (b2, tuned)):
        for rect, v in zip(bars, vals):
            ax.text(rect.get_width() + 1.2, rect.get_y() + rect.get_height() / 2, "%.1f%%" % v,
                    va="center", ha="left", color="#e8edf2", fontsize=11)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.5, color="#c9d1d9")
    ax.set_xlim(0, 112)
    ax.set_xlabel("All SOP rules pass (%) — higher is better", color="#9aa4b2", fontsize=11)
    ax.tick_params(axis="x", colors="#9aa4b2", labelsize=10)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#2a3038")
    ax.grid(axis="x", color="#1e242c", linewidth=1)
    ax.set_axisbelow(True)

    fig.text(0.012, 0.962, "Australian SMB front-desk reply model — before vs after fine-tune",
             fontsize=18, color="#f0f6fc", fontweight="bold")
    fig.text(0.012, 0.925,
             "Deterministic SOP-compliance checks · Qwen3-4B-Instruct-2507 4-bit · LoRA r16, 16 layers, 2 epochs · greedy decoding",
             color="#9aa4b2", fontsize=10.5)
    leg = fig.legend(loc="upper right", bbox_to_anchor=(0.985, 0.955), frameon=False, fontsize=10)
    for t in leg.get_texts():
        t.set_color("#c9d1d9")
    fig.text(0.012, 0.015, "Synthetic + hand-written data, 9 AU trades, EN/ZH. SOP rules supplied in the prompt, not trained in. "
                           "Escalation recall = all checks pass on rows where the SOP says to escalate.",
             color="#6b7280", fontsize=8.6)
    fig.tight_layout(rect=(0, 0.035, 1, 0.895))
    out = os.path.join(ROOT, "docs", "benchmark.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, facecolor=fig.get_facecolor())
    print("wrote", out)


if __name__ == "__main__":
    main()
