#!/usr/bin/env python3
"""Drop-in AU Front Desk CLI — paste any business SOP file + customer message, get a draft reply.

Works with any OpenAI-compatible local server (Ollama, llama.cpp `llama-server`, vLLM)
or directly with MLX on Apple Silicon.

Examples:
  # Via Ollama / llama.cpp / vLLM (default http://127.0.0.1:11434/v1)
  python3 v2/frontdesk.py --business config/bright-spark.txt --msg "Power point smoking in Southport!"

  # Via Apple Silicon MLX directly
  python3 v2/frontdesk.py --mlx clawconnect/au-frontdesk-4b-v0.2-MLX-8bit --business config/bright-spark.txt --msg "你好，退租清洁多少钱？"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import SYSTEM_PROMPT_V2  # noqa: E402


def call_openai_compat(base_url: str, model: str, api_key: str, messages: list[dict], max_tokens: int, temperature: float) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def call_mlx(model_path: str, adapter_path: str | None, messages: list[dict], max_tokens: int, temperature: float) -> str:
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    loaded = load(model_path, adapter_path=adapter_path)
    model, tok = loaded[0], loaded[1]
    try:
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True)
    return generate(model, tok, prompt=prompt, max_tokens=max_tokens, sampler=make_sampler(temp=temperature), verbose=False).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="AU Front Desk 4B — local customer-reply drafter")
    ap.add_argument("--business", required=True, help="Path to plain-text COMPANY + SOP / BUSINESS RULES file")
    ap.add_argument("--msg", required=True, help="Incoming customer message (SMS, email, form, EN or 中文)")
    ap.add_argument("--channel", default="SMS", help="Channel label: SMS, EMAIL, FORM, WECHAT")
    ap.add_argument("--base-url", default=os.environ.get("FRONTDESK_BASE_URL", "http://127.0.0.1:11434/v1"))
    ap.add_argument("--model", default=os.environ.get("FRONTDESK_MODEL", "au-frontdesk-4b"))
    ap.add_argument("--api-key", default=os.environ.get("FRONTDESK_API_KEY", "local"))
    ap.add_argument("--mlx", default=None, help="Run directly via mlx-lm (local path or HF repo)")
    ap.add_argument("--adapter", default=None, help="Optional MLX LoRA adapter path")
    ap.add_argument("--max-tokens", type=int, default=260)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    business_block = open(args.business, encoding="utf-8").read().strip()
    user_prompt = f"{business_block}\n\nCUSTOMER MESSAGE ({args.channel.upper()})\n{args.msg.strip()}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_V2},
        {"role": "user", "content": user_prompt},
    ]

    if args.mlx:
        reply = call_mlx(args.mlx, args.adapter, messages, args.max_tokens, args.temperature)
    else:
        reply = call_openai_compat(args.base_url, args.model, args.api_key, messages, args.max_tokens, args.temperature)

    print(reply)


if __name__ == "__main__":
    main()
