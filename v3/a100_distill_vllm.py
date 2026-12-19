#!/usr/bin/env python3
"""Ultra-fast batched vLLM multi-teacher distillation on Colab A100 (zero rate limits).

Uses diverse open frontier teacher models in batched vLLM (100+ prompts/batch) and
filters every output strictly through `v3/verifier.py(require_state=True)` with 1 repair pass.
Appends cleanly to existing OpenCode Go frontier JSONL files (skips already-verified IDs!).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from humanize_sft_data import humanize_reply_text  # noqa: E402
from prompts import REPLY_RE, STATE_RE  # noqa: E402
import verifier as V  # noqa: E402


def _clean_gen(raw: str) -> str:
    gen = (raw or "").strip()
    if "</think>" in gen:
        gen = gen.split("</think>", 1)[1].strip()
    sm = STATE_RE.search(gen)
    rm = REPLY_RE.search(gen)
    if sm and rm:
        clean_rep = humanize_reply_text(rm.group(1).strip())
        return f"<state>{sm.group(1).strip()}</state>\n<reply>{clean_rep}</reply>"
    return gen


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def apply_tmpl(tok, messages: list[dict]) -> str:
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def run_pass(llm: LLM, tok, model_id: str, prompts_rows: list[dict], out_path: str,
             batch_size: int = 128, temp: float = 0.25) -> int:
    done = {r["id"] for r in load_jsonl(out_path)}
    todo = [r for r in prompts_rows if r["id"] not in done]
    if not todo:
        print(f"[{os.path.basename(out_path)}] Already complete ({len(done)} rows).", flush=True)
        return 0

    print(f"[{model_id}] Distilling {len(todo)} remaining rows into {os.path.basename(out_path)}...", flush=True)
    sp = SamplingParams(temperature=temp, top_p=0.9, max_tokens=420)
    sp_fix = SamplingParams(temperature=0.1, top_p=0.9, max_tokens=420)

    verified = 0
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as fout:
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            txts = [apply_tmpl(tok, r["messages"]) for r in batch]
            outs = llm.generate(txts, sp, use_tqdm=False)

            need_fix = []
            for r, o in zip(batch, outs):
                gen = _clean_gen(o.outputs[0].text)
                c = V.check_output(gen, r["meta"], require_state=True)
                if all(c.values()):
                    rec = {
                        "id": r["id"],
                        "messages": r["messages"] + [{"role": "assistant", "content": gen}],
                        "meta": r["meta"],
                        "teacher": model_id,
                        "repaired": False,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    verified += 1
                else:
                    failed = [k for k, v in c.items() if not v]
                    need_fix.append((r, gen, failed))

            if need_fix:
                fix_txts = []
                for r, gen, failed in need_fix:
                    nudge = (
                        f"Your previous draft failed these checks: {', '.join(failed)}. "
                        f"Fix ONLY those issues and output exact <state>...</state> and <reply>...</reply>."
                    )
                    m2 = r["messages"] + [{"role": "assistant", "content": gen}, {"role": "user", "content": nudge}]
                    fix_txts.append(apply_tmpl(tok, m2))
                outs2 = llm.generate(fix_txts, sp_fix, use_tqdm=False)
                for (r, _, _), o2 in zip(need_fix, outs2):
                    gen2 = _clean_gen(o2.outputs[0].text)
                    c2 = V.check_output(gen2, r["meta"], require_state=True)
                    if all(c2.values()):
                        rec = {
                            "id": r["id"],
                            "messages": r["messages"] + [{"role": "assistant", "content": gen2}],
                            "meta": r["meta"],
                            "teacher": model_id,
                            "repaired": True,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        verified += 1

            fout.flush()
            done_n = min(start + batch_size, len(todo))
            dt = max(time.time() - t0, 0.1)
            print(f"  [{done_n}/{len(todo)}] verified={verified} ({100*verified/done_n:.1f}%) | {done_n/dt:.1f} rows/s", flush=True)
    return verified


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=2048)
    args = ap.parse_args()

    llm = LLM(model=args.model, max_model_len=args.max_len, gpu_memory_utilization=0.90, trust_remote_code=True)
    tok = llm.get_tokenizer()

    jobs = [
        ("train_prompts.jsonl", "train_sft.jsonl"),
        ("train_prompts_expand.jsonl", "train_sft_expand.jsonl"),
        ("train_prompts_hard.jsonl", "train_sft_hard.jsonl"),
    ]
    total_new = 0
    for inp, out in jobs:
        rows = load_jsonl(os.path.join(args.data_dir, inp))
        total_new += run_pass(llm, tok, args.model, rows, os.path.join(args.data_dir, out), batch_size=args.batch_size)
    print(f"ALL DONE! Newly verified rows added by {args.model}: {total_new}", flush=True)


if __name__ == "__main__":
    main()
