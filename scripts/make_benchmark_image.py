#!/usr/bin/env python3
"""Render docs/benchmark.png — base vs Qwen3.5-4B zero-shot vs tuned (v0.1.1 audited scorer)."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from score_predictions import check, extract_phone  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_preds(path):
    out = {}
    p = os.path.join(ROOT, path)
    if not os.path.exists(p):
        return out
    for l in open(p, encoding="utf-8"):
        if l.strip():
            d = json.loads(l)
            out[d["id"]] = d.get("pred", "")
    return out


def score_all(rows, preds):
    ok = n = 0
    for r in rows:
        c = check(preds.get(r["id"], ""), r["meta"], phone=extract_phone(r))
        ok += int(all(c.values()))
        n += 1
    return 100.0 * ok / n if n else 0.0, ok, n


def score_direct_escalation(rows, preds):
    ok = n = 0
    for r in rows:
        if not r["meta"].get("escalate"):
            continue
        c = check(preds.get(r["id"], ""), r["meta"], phone=extract_phone(r))
        ok += int(c.get("escalate_phone", False) and c.get("escalate_no_booking_link", True))
        n += 1
    return 100.0 * ok / n if n else 0.0, ok, n


def main():
    ev = [json.loads(l) for l in open(os.path.join(ROOT, "data/eval.jsonl"), encoding="utf-8")]
    pr = [json.loads(l) for l in open(os.path.join(ROOT, "data/human_probes.jsonl"), encoding="utf-8")]
    nd = set(json.load(open(os.path.join(ROOT, "data/neardupe_eval_ids.json"))))
    evd = [r for r in ev if r["id"] not in nd]
    zh = [r for r in ev if r["meta"]["lang"] == "zh"]

    be, te = load_preds("preds/base_eval.jsonl"), load_preds("preds/tuned_eval.jsonl")
    bp, tp = load_preds("preds/base_probes.jsonl"), load_preds("preds/tuned_probes.jsonl")
    qe = load_preds("preds/qwen35_eval.jsonl")
    qp = load_preds("preds/qwen35_probes.jsonl")
    has_rival = bool(qe) and bool(qp)

    metrics = []
    # name, (base eval fn), (rival), (tuned)
    metrics.append(("Synthetic validation\n(200 scenarios, all checks)",
                    score_all(ev, be), score_all(ev, qe) if has_rival else None, score_all(ev, te)))
    metrics.append(("Validation, deduped\n(118, no near-dupe in train)",
                    score_all(evd, be), score_all(evd, qe) if has_rival else None, score_all(evd, te)))
    metrics.append(("Hand-written probes\n(26 unseen messages)",
                    score_all(pr, bp), score_all(pr, qp) if has_rival else None, score_all(pr, tp)))
    metrics.append(("Direct escalation check\n(29 val escalate rows: phone & no link)",
                    score_direct_escalation(ev, be),
                    score_direct_escalation(ev, qe) if has_rival else None,
                    score_direct_escalation(ev, te)))
    metrics.append(("Chinese enquiries\n(15 of 200 validation rows)",
                    score_all(zh, be), score_all(zh, qe) if has_rival else None, score_all(zh, te)))

    labels = [m[0] for m in metrics]
    base = [m[1][0] for m in metrics]
    rival = [m[2][0] if m[2] else 0.0 for m in metrics]
    tuned = [m[3][0] for m in metrics]

    fig, ax = plt.subplots(figsize=(13.6, 8.0), dpi=150)
    fig.patch.set_facecolor("#0e1116")
    ax.set_facecolor("#0e1116")
    y = list(range(len(labels)))[::-1]

    if has_rival:
        h = 0.26
        b1 = ax.barh([i + h for i in y], base, height=h, color="#59606d", label="Base Qwen3-4B-Instruct-2507")
        b2 = ax.barh(y, rival, height=h, color="#6ea8fe", label="Qwen3.5-4B zero-shot (same prompt)")
        b3 = ax.barh([i - h for i in y], tuned, height=h, color="#3ddc97", label="+ LoRA (v0.1)")
        for bars, vals, tuples in ((b1, base, [m[1] for m in metrics]),
                                   (b2, rival, [m[2] for m in metrics]),
                                   (b3, tuned, [m[3] for m in metrics])):
            for rect, val, tup in zip(bars, vals, tuples):
                txt = "%.1f%% (%d/%d)" % (tup[0], tup[1], tup[2])
                ax.text(rect.get_width() + 1.0, rect.get_y() + rect.get_height() / 2, txt,
                        va="center", ha="left", color="#e8edf2", fontsize=9.5)
    else:
        h = 0.36
        b1 = ax.barh([i + h / 2 for i in y], base, height=h, color="#59606d", label="Base Qwen3-4B-Instruct-2507")
        b2 = ax.barh([i - h / 2 for i in y], tuned, height=h, color="#3ddc97", label="+ LoRA (v0.1)")
        for bars, tuples in ((b1, [m[1] for m in metrics]), (b2, [m[3] for m in metrics])):
            for rect, tup in zip(bars, tuples):
                ax.text(rect.get_width() + 1.2, rect.get_y() + rect.get_height() / 2,
                        "%.1f%% (%d/%d)" % (tup[0], tup[1], tup[2]),
                        va="center", ha="left", color="#e8edf2", fontsize=10.5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.5, color="#c9d1d9")
    ax.set_xlim(0, 132)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Automated checks pass (%) — greedy decoding, same prompt", color="#9aa4b2", fontsize=11)
    ax.tick_params(axis="x", colors="#9aa4b2", labelsize=10)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#2a3038")
    ax.grid(axis="x", color="#1e242c", linewidth=1)
    ax.set_axisbelow(True)

    fig.text(0.015, 0.965, "AU Front Desk 4B (v0.1.1 audit) — base vs Qwen3.5 zero-shot vs LoRA",
             fontsize=17.5, color="#f0f6fc", fontweight="bold")
    fig.text(0.015, 0.930,
             "Direct escalation & SOP rule checks · Qwen3-4B-Instruct-2507 4-bit + LoRA r16, 16 layers, 2 epochs · Qwen3.5-4B 8-bit zero-shot, thinking off",
             color="#9aa4b2", fontsize=10)
    leg = fig.legend(loc="upper right", bbox_to_anchor=(0.985, 0.960), frameon=False, fontsize=9.5)
    for t in leg.get_texts():
        t.set_color("#c9d1d9")
    fig.text(0.015, 0.014,
             "Synthetic validation (same generator as train) + 26 probes (EN/ZH). Automated checks only — tone/empathy regressed on EN complaints & emergencies (known v0.1 limit).",
             color="#9aa4b2", fontsize=8.8)
    fig.tight_layout(rect=(0, 0.038, 1, 0.895))
    out = os.path.join(ROOT, "docs", "benchmark.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, facecolor=fig.get_facecolor())
    print("wrote", out)


if __name__ == "__main__":
    main()
