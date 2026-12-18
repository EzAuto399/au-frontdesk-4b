# smb-enquiry-model

Open dataset + small language model that turns a messy customer enquiry into a
structured lead record **and** a draft reply that follows the business's own
SOP / rubric.

- **Status (18 Dec 2026):** dataset generated — 1,200 train / 200 held-out. Tuning next.
- **Licence:** Apache-2.0 (to be added before publish)
- **Account:** https://huggingface.co/clawconnect · https://github.com/EzAuto399

## Task (v1)

Input — one prompt built from:

1. `COMPANY` block — name, trade, service ids, area, booking link, phone, hours, owner
2. `SOP / RUBRIC` — `must_do`, `must_not`, `escalate_if`, `tone` (supplied at call time; never trained in)
3. `CUSTOMER MESSAGE` — SMS, email or web form; English or Chinese

Output — one JSON object:

```json
{"lead": {"service": "switchboard", "suburb": "Broadbeach", "urgency": "emergency",
          "budget_band": null, "next_action": "escalate"},
 "reply": "...draft reply...", "asks": [],
 "escalate": {"needed": true, "reason": "safety"}}
```

- `service` — an id from `COMPANY.services`, or `unknown`
- `suburb` — string or `null`
- `urgency` — `emergency` | `soon` | `routine`
- `budget_band` — `under_500` | `500_to_1500` | `1500_to_5000` | `over_5000` | `null`
- `next_action` — `book` | `ask_missing_info` | `escalate`
- `escalate.reason` — `safety` | `complaint` | `outside_area` | `""`

Every `reply` is a **draft a person approves** before anything is sent.

## Files

| Path | What |
|---|---|
| `scripts/generate_dataset.py` | synthetic generator (stdlib only, seed `20261218`) |
| `data/train.jsonl` | 1,200 chat-format rows (system / user / assistant) |
| `data/eval.jsonl` | 200 held-out rows, each with `meta` for the deterministic scorer |
| `scripts/score_predictions.py` | rule-compliance + lead-field scorer (added with the eval run) |

## Reproduce

```sh
python3.12 scripts/generate_dataset.py --out data --seed 20261218
```

## Data is synthetic

No real customer, company or client data. Trades, suburbs, names and messages
are invented from templates; the generator injects unseen SOP rule
combinations, languages, channels and escalation triggers.
