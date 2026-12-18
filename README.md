# smb-enquiry-model

Open dataset + small language model that writes the **customer reply** for an
Australian small business, following the business's own SOP / rubric.

- **Status (18 Dec 2026):** dataset generated — 1,200 train / 200 held-out. Tuning next.
- **Licence:** Apache-2.0 (to be added before publish)
- **Account:** https://huggingface.co/clawconnect · https://github.com/EzAuto399

## Task (v1)

Input — one prompt built from:

1. `COMPANY` block — name, trade, service ids, area, booking link, phone, hours, owner
2. `SOP / RUBRIC` — `must_do`, `must_not`, `escalate_if`, `tone` (supplied at call time; never trained in)
3. `CUSTOMER MESSAGE` — SMS, email or web form; English or Chinese

Output — **the reply draft, plain text only**: one message in the customer's
language, short and human, following the SOP exactly. A person approves it
before anything is sent.

No JSON, no lead record, no actions — the model only writes the response.

## Files

| Path | What |
|---|---|
| `scripts/generate_dataset.py` | synthetic generator (stdlib only, seed `20261218`) |
| `data/train.jsonl` | 1,200 chat-format rows (system / user / assistant → reply) |
| `data/eval.jsonl` | 200 held-out rows, each with `meta` for the deterministic scorer |
| `config/bright-spark.json` | example per-business config (the "plug") |
| `scripts/score_predictions.py` | rule-compliance scorer (added with the eval run) |

## Reproduce

```sh
python3.12 scripts/generate_dataset.py --out data --seed 20261218
```

## Data is synthetic

No real customer, company or client data. Trades, suburbs, names and messages
are invented from templates; the generator injects unseen SOP rule
combinations, languages, channels and escalation triggers.
