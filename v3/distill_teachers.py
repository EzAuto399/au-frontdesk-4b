#!/usr/bin/env python3
"""Multi-teacher frontier distillation + deterministic rejection sampling for AU Front Desk v0.3.

Rotates across diverse model families (DeepSeek, Gemini, GLM, Kimi) via OpenCode Go Plus,
validating every output with `v3/verifier.py(require_state=True)`. If draft #1 misses any rule,
performs 1 targeted self-correction pass before accepting or rejecting.

Resumable: appends verified rows immediately to `--out` and skips already-completed IDs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
import urllib.request
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verifier as V  # noqa: E402

API_URL = "https://opencode.ai/zen/go/v1/chat/completions"
DEFAULT_TEACHERS = ["deepseek-v4.1-flash", "glm-5.3-flash", "kimi-k3", "gemini-4-argon"]


def load_opencode_key() -> str:
    env_key = os.environ.get("OPENCODE_GO_API_KEY")
    if env_key:
        return env_key.strip().strip('"').strip("'")
    env_path = os.path.expanduser("~/.hermes/profiles/chief/.env")
    for line in open(env_path, encoding="utf-8"):
        if line.startswith("OPENCODE_GO_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPENCODE_GO_API_KEY not found")


def call_teacher(key: str, model: str, messages: list[dict], max_tokens: int = 420) -> str:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.3,
    }
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent": "hermes-cli/1.0",
            "x-opencode-session": str(uuid.uuid4()),
        },
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        d = json.loads(r.read().decode("utf-8"))
    return (d["choices"][0]["message"].get("content") or "").strip()


def distill_one(row: dict, key: str, teachers: list[str], idx: int) -> dict | None:
    # Try primary teacher (by round-robin), with 1 repair turn if verifier fails, else fallback teacher.
    primary = teachers[idx % len(teachers)]
    fallback = teachers[(idx + 1) % len(teachers)]
    meta = row["meta"]

    for attempt_model in (primary, fallback):
        try:
            out = call_teacher(key, attempt_model, row["messages"])
            checks = V.check_output(out, meta, require_state=True)
            if all(checks.values()):
                return {
                    "id": row["id"],
                    "messages": row["messages"] + [{"role": "assistant", "content": out}],
                    "meta": meta,
                    "teacher": attempt_model,
                    "repaired": False,
                }
            failed = [k for k, v in checks.items() if not v]
            nudge = (
                f"Your previous draft failed these checks: {', '.join(failed)}. "
                f"Fix ONLY those issues and output exact <state>...</state> and <reply>...</reply>."
            )
            out2 = call_teacher(
                key, attempt_model,
                row["messages"] + [{"role": "assistant", "content": out}, {"role": "user", "content": nudge}],
            )
            checks2 = V.check_output(out2, meta, require_state=True)
            if all(checks2.values()):
                return {
                    "id": row["id"],
                    "messages": row["messages"] + [{"role": "assistant", "content": out2}],
                    "meta": meta,
                    "teacher": attempt_model,
                    "repaired": True,
                }
        except Exception:
            time.sleep(0.5)
            continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--teachers", default=",".join(DEFAULT_TEACHERS))
    args = ap.parse_args()

    key = load_opencode_key()
    teachers = [t.strip() for t in args.teachers.split(",") if t.strip()]
    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    if args.limit > 0:
        rows = rows[:args.limit]

    done_ids = set()
    if os.path.exists(args.out):
        for l in open(args.out, encoding="utf-8"):
            if l.strip():
                try:
                    done_ids.add(json.loads(l)["id"])
                except Exception:
                    pass
    todo = [(i, r) for i, r in enumerate(rows) if r["id"] not in done_ids]
    print(f"Loaded {len(rows)} prompts | already done={len(done_ids)} | todo={len(todo)} | teachers={teachers}", flush=True)
    if not todo:
        return

    lock = threading.Lock()
    ok = fail = 0
    t0 = time.time()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fout = open(args.out, "a", encoding="utf-8")

    def work(item):
        i, r = item
        return distill_one(r, key, teachers, i)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(work, todo):
                with lock:
                    if res is not None:
                        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fout.flush()
                        ok += 1
                    else:
                        fail += 1
                    n = ok + fail
                    if n % 20 == 0 or n == len(todo):
                        dt = max(time.time() - t0, 0.1)
                        print(f"[{n}/{len(todo)}] verified={ok} ({100*ok/n:.1f}%) rejected={fail} | {n/dt:.2f} rows/s", flush=True)
    finally:
        fout.close()


if __name__ == "__main__":
    main()
