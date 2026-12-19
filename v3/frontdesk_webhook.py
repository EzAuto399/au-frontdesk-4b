#!/usr/bin/env python3
"""Plug-and-play AU Front Desk v0.3 webhook & local server with 150ms auto-retry + edit flywheel.

Paste ANY business's plain-text `business.txt` (company info + SOP), point at any OpenAI-compatible
local server (Ollama, llama-server, vLLM), and get:
  - Parsed `<state>` JSON (for CRM/SMS/urgent routing)
  - Clean customer-ready `<reply>` draft
  - Automatic 1-shot retry if `<reply>` dropped a phone or booking link listed in `<state>`
  - `/log-edit` endpoint that saves human `[Edit]` diffs to `edits_flywheel.jsonl` for future DPO/GRPO!

Run:
  python3 v3/frontdesk_webhook.py --business config/bright-spark.txt --port 8787
Test:
  curl -s http://127.0.0.1:8787/draft -H "Content-Type: application/json" \
    -d '{"channel":"SMS","message":"Power point sparking in Southport!"}'
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from action_router import route_action  # noqa: E402
from humanize_sft_data import humanize_reply_text  # noqa: E402
from prompts import SYSTEM_PROMPT_V3, parse_state_and_reply  # noqa: E402


def call_llm(base_url: str, model: str, api_key: str, messages: list[dict], max_tokens: int = 320) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "au-frontdesk/0.3",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def extract_entity(business_text: str, key: str) -> str:
    m = re.search(rf"^{key}:\s*(.+)$", business_text, re.M | re.I)
    return m.group(1).strip() if m else ""


def draft_with_retry(business_text: str, channel: str, message: str,
                     base_url: str, model: str, api_key: str,
                     history: list[dict] | None = None) -> dict:
    t0 = time.time()
    phone = extract_entity(business_text, "phone")
    booking_link = extract_entity(business_text, "booking_link")

    msgs = [{"role": "system", "content": SYSTEM_PROMPT_V3}]
    if history:
        msgs.append({"role": "user", "content": f"{business_text}\n\n<customer_message channel=\"{channel}\" turn=\"1\">\n{history[0]['user']}\n</customer_message>"})
        msgs.append({"role": "assistant", "content": history[0]["assistant"]})
        msgs.append({"role": "user", "content": f"<customer_message channel=\"{channel}\" turn=\"2\">\n{message}\n</customer_message>"})
    else:
        msgs.append({"role": "user", "content": f"{business_text}\n\n<customer_message channel=\"{channel}\" turn=\"1\">\n{message}\n</customer_message>"})

    raw = call_llm(base_url, model, api_key, msgs)
    state, reply = parse_state_and_reply(raw)

    # Zero-cost deterministic consistency check + single 150ms auto-retry
    missing = []
    if state:
        inc = state.get("include", "").lower()
        exc = state.get("exclude", "").lower()
        if "phone" in inc and phone and phone not in reply:
            missing.append(f"include exact phone number {phone}")
        if "000" in inc and "000" not in reply:
            missing.append("tell them to get safe and call 000 first")
        if "booking_link" in inc and booking_link and booking_link not in reply:
            missing.append(f"include exact booking link {booking_link}")
        if "booking_link" in exc and booking_link and booking_link in reply:
            missing.append("remove the booking link (this is an escalation)")

    retried = False
    if missing:
        retried = True
        nudge = "Your previous <reply> missed: " + "; ".join(missing) + ". Fix only that and return <state> and <reply>."
        msgs2 = msgs + [{"role": "assistant", "content": raw}, {"role": "user", "content": nudge}]
        raw = call_llm(base_url, model, api_key, msgs2)
        state, reply = parse_state_and_reply(raw)

    return {
        "state": state or {},
        "routing": route_action(state, reply, phone),
        "reply_draft": humanize_reply_text(reply),
        "retried": retried,
        "latency_ms": round((time.time() - t0) * 1000),
    }


def make_handler(business_text: str, base_url: str, model: str, api_key: str, flywheel_path: str):
    v3_dir = os.path.dirname(os.path.abspath(__file__))

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                html = open(os.path.join(v3_dir, "playground.html"), "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif self.path.startswith("/preset?name="):
                name = os.path.basename(self.path.split("name=", 1)[1].split("&")[0])
                p = os.path.join(v3_dir, "businesses", name)
                if os.path.isfile(p):
                    raw = open(p, "rb").read()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self._send(404, {"error": "preset not found"})
            else:
                self._send(404, {"error": "use GET / or POST /draft or POST /log-edit"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            if self.path == "/draft":
                res = draft_with_retry(
                    business_text=data.get("business_text") or business_text,
                    channel=data.get("channel", "SMS"),
                    message=data.get("message", ""),
                    base_url=base_url, model=model, api_key=api_key,
                    history=data.get("history"),
                )
                self._send(200, res)
            elif self.path == "/log-edit":
                # Data flywheel: every human [Edit] becomes a real-world preference pair!
                rec = {
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "prompt": data.get("prompt", ""),
                    "model_draft": data.get("model_draft", ""),
                    "human_sent": data.get("human_sent", ""),
                    "edited": data.get("model_draft", "").strip() != data.get("human_sent", "").strip(),
                }
                os.makedirs(os.path.dirname(flywheel_path) or ".", exist_ok=True)
                with open(flywheel_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self._send(200, {"logged": True, "edited": rec["edited"]})
            else:
                self._send(404, {"error": "use POST /draft or POST /log-edit"})

        def log_message(self, format, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description="AU Front Desk v0.3 plug-and-play webhook server")
    ap.add_argument("--business", required=True, help="Path to plain-text COMPANY + SOP file")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--base-url", default=os.environ.get("FRONTDESK_BASE_URL", "http://127.0.0.1:11434/v1"))
    ap.add_argument("--model", default=os.environ.get("FRONTDESK_MODEL", "au-frontdesk-4b"))
    ap.add_argument("--api-key", default=os.environ.get("FRONTDESK_API_KEY", "local"))
    ap.add_argument("--flywheel", default="data/v3/edits_flywheel.jsonl")
    args = ap.parse_args()

    biz_text = open(args.business, encoding="utf-8").read().strip()
    srv = http.server.HTTPServer((args.host, args.port), make_handler(biz_text, args.base_url, args.model, args.api_key, args.flywheel))
    print(f"AU Front Desk webhook listening on http://{args.host}:{args.port} (model={args.model})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
