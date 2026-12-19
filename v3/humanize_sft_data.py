#!/usr/bin/env python3
"""Deterministic anti-slop & natural-voice humanizer for AU Front Desk v0.3 SFT data.

Applies blader/humanizer rules to every distilled `<reply>` before SFT/GRPO:
  - Strips em-dashes (—), en-dashes (–), and spaced hyphens ( - ) while preserving URLs & phone numbers
  - Replaces curly quotes and markdown boldface with plain SMS-ready text
  - Rewrites robotic AI-slop openers/fillers ("Thanks for reaching out", "I'd be happy to assist",
    "Please don't hesitate to", "I understand your frustration", "Rest assured", "in order to",
    "right up our alley", "竭诚为您服务") into natural Aussie English / conversational Chinese
  - Re-verifies every cleaned row with `v3/verifier.py(require_state=True)` and reports yield.
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verifier as V  # noqa: E402
from prompts import REPLY_RE, STATE_RE, SYSTEM_PROMPT_V3  # noqa: E402

URL_PLACEHOLDER_RE = re.compile(r"https?://\S+")

SLOP_REPLACEMENTS = [
    (re.compile(r"\b(?:thank\s+you|thanks)\s+for\s+reaching\s+out[.!,]?\s*", re.I), ""),
    (re.compile(r"\b(?:i(?:'d| would)\s+be\s+)?happy\s+to\s+assist(?:\s+you)?(?:\s+with\s+that)?", re.I), "happy to help"),
    (re.compile(r"\b(?:please\s+)?do(?:n't|\s+not)\s+hesitate\s+to\s+", re.I), "feel free to "),
    (re.compile(r"\bi\s+understand\s+your\s+frustration[.!,]?\s*", re.I), "Sorry about the hassle. "),
    (re.compile(r"\brest\s+assured,?\s*", re.I), ""),
    (re.compile(r"\bi\s+hope\s+this\s+helps[.!]?\s*", re.I), ""),
    (re.compile(r"\bright\s+up\s+our\s+alley\b", re.I), "something we handle regularly"),
    (re.compile(r"\bat\s+this\s+point\s+in\s+time\b", re.I), "right now"),
    (re.compile(r"\bin\s+order\s+to\b", re.I), "to"),
    (re.compile(r"\b(?:certainly|of\s+course)!\s*", re.I), ""),
    (re.compile(r"\bseamless\b", re.I), "smooth"),
    (re.compile(r"\bdelve\b", re.I), "look"),
    (re.compile(r"竭诚为您服务[。！]?", re.I), "我们会尽力帮您处理。"),
    (re.compile(r"\*\*([^*]+)\*\*"), r"\1"),
]


def humanize_reply_text(text: str) -> str:
    # Protect URLs from punctuation cleanup
    urls: list[str] = []

    def _hide(m):
        urls.append(m.group(0))
        return f"__URL{len(urls)-1}__"

    s = URL_PLACEHOLDER_RE.sub(_hide, text)
    # Straighten curly quotes
    s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    # Strip em-dashes, en-dashes, spaced hyphens -> clean commas (or " to " for day/hour ranges like Mon–Fri)
    s = re.sub(r"\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun|\d{1,2}(?::\d{2})?(?:am|pm)?)\s*[–—]\s*(Mon|Tue|Wed|Thu|Fri|Sat|Sun|\d{1,2}(?::\d{2})?(?:am|pm)?)\b", r"\1 to \2", s, flags=re.I)
    s = re.sub(r"\s*[—–]\s*", ", ", s)
    s = re.sub(r"\s+-\s+", ", ", s)
    # Strip AI slop clichés
    for pat, repl in SLOP_REPLACEMENTS:
        s = pat.sub(repl, s)
    # Clean up double punctuation / leading comma after greeting
    s = re.sub(r",\s*,+", ", ", s)
    s = re.sub(r"([.!?])\s*,\s*", r"\1 ", s)
    s = re.sub(r"\b(Hi|Hey|G'day)(\s+[A-Z][a-z]+)?,\s*([a-z])", lambda m: f"{m.group(1)}{m.group(2) or ''}, {m.group(3)}", s)
    s = re.sub(r"[ \t]{2,}", " ", s).strip()
    # Restore URLs
    for i, u in enumerate(urls):
        s = s.replace(f"__URL{i}__", u)
    return s


def humanize_file(path: str) -> tuple[int, int]:
    if not os.path.exists(path):
        return (0, 0)
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    kept = []
    for r in rows:
        # Refresh system prompt to latest anti-slop SYSTEM_PROMPT_V3
        if r.get("messages") and r["messages"][0].get("role") == "system":
            r["messages"][0]["content"] = SYSTEM_PROMPT_V3
        if r.get("meta", {}).get("suite") == "identity":
            kept.append(r)
            continue
        ans = r["messages"][-1]["content"]
        sm = STATE_RE.search(ans)
        rm = REPLY_RE.search(ans)
        if not (sm and rm):
            continue
        clean_rep = humanize_reply_text(rm.group(1).strip())
        new_ans = f"<state>{sm.group(1).strip()}</state>\n<reply>{clean_rep}</reply>"
        checks = V.check_output(new_ans, r["meta"], require_state=True)
        if all(checks.values()):
            r["messages"][-1]["content"] = new_ans
            kept.append(r)
    with open(path, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return (len(kept), len(rows))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        k, tot = humanize_file(p)
        print(f"[humanize] {os.path.basename(p)}: kept {k}/{tot} ({100*k/max(tot,1):.1f}%) clean anti-slop rows", flush=True)
