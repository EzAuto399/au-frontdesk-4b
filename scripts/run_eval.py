#!/usr/bin/env python3
"""Run a model over the eval prompts and save its replies.

Usage:
  python scripts/run_eval.py --model <path-or-hf-id> --eval data/eval.jsonl \
      --out preds/<name>.jsonl [--limit N] [--max-tokens 220]

Each line of --out: {"id": "eval_0000", "pred": "<reply>"}
"""
from __future__ import annotations

import argparse
import json
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval", default="data/eval.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--adapter-path", default=None)
    args = ap.parse_args()

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler

    rows = [json.loads(l) for l in open(args.eval, encoding="utf-8")]
    if args.limit:
        rows = rows[args.start:args.start + args.limit]
    else:
        rows = rows[args.start:]

    loaded = load(args.model, adapter_path=args.adapter_path)
    model, tok = loaded[0], loaded[1]
    sampler = make_sampler(temp=0.0)
    t0 = time.time()
    with open(args.out, "a", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            msgs = r["messages"][:2]  # system + user only
            try:
                prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
            except Exception:
                prompt = tok.apply_chat_template(msgs, add_generation_prompt=True)
            out = generate(model, tok, prompt=prompt, max_tokens=args.max_tokens, sampler=sampler, verbose=False)
            f.write(json.dumps({"id": r["id"], "pred": out.strip()}, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    print("done", len(rows), "rows in", round(time.time() - t0), "s ->", args.out)


if __name__ == "__main__":
    main()
