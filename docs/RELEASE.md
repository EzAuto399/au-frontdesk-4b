# Introducing AU Front Desk 4B

A 4B open-weights reply model for Australian small businesses. Give it the company block, the
SOP rules and a customer message (SMS, email or web form — English or 中文), and it writes the
reply the front desk should send.

- **Base:** Qwen3-4B-Instruct-2507 (Apache-2.0), 4-bit MLX
- **Method:** LoRA r16 · 16 layers · q/k/v/o/gate/up/down · 2 epochs (2,400 iters, batch 1) over 1,200 synthetic scenarios
- **Data:** synthetic generator (9 AU trades, EN/ZH) + 26 hand-written probes
- **Licence:** Apache-2.0
- **Model:** https://huggingface.co/clawconnect/au-frontdesk-4b-lora
- **Dataset:** https://huggingface.co/datasets/clawconnect/au-frontdesk-4b-data

## Results — all SOP rules pass (greedy decoding, same prompt for base and tuned)

| Split | Base Qwen3-4B | + LoRA |
|---|---:|---:|
| Held-out eval (200 scenarios) | 90.5% | **100.0%** |
| Held-out, deduped (118 — no near-dupe in train) | 87.3% | **100.0%** |
| Hand-written probes (26 unseen messages) | 80.8% | **96.2%** |
| Escalation recall (29 rows the SOP says escalate) | 79.3% | **100.0%** |
| Chinese enquiries (15 of the 200) | 0.0% | **100.0%** |

![benchmark](docs/benchmark.png)

Samples: [`docs/samples.md`](docs/samples.md) — Chinese enquiry (base answers English, tuned answers
Chinese), safety emergency (base omits the suburb, tuned names it), normal booking (base wrongly says
"outside our service area"), Chinese complaint (tuned escalates).

## What the fine-tune actually changed

- **Language mirror.** The base answered every Chinese enquiry in English (0/15). Tuned: 15/15.
- **Escalation.** Complaints and safety emergencies now produce the escalate reply (owner call-back +
  phone) instead of a booking link.
- **Small rule slips.** Missing suburb mentions and booking links fixed on the held-out split.

## How to use it

1. Load `mlx-community/Qwen3-4B-Instruct-2507-4bit`… or the adapter directly in mlx-lm:

```python
from mlx_lm import load, generate

model, tok = load("models/qwen3-4b-instruct-2507-4bit", adapter_path="adapters")
prompt = tok.apply_chat_template(messages, add_generation_prompt=True)
print(generate(model, tok, prompt=prompt, max_tokens=220))
```

2. Prompt shape: `SYSTEM_PROMPT` (in `scripts/generate_dataset.py`) → user message =
   `COMPANY` block · `SOP / RUBRIC` block · `CUSTOMER MESSAGE`. The model returns the reply text only.

## Limitations

- **Synthetic data.** 1,200 scenarios from a template generator; 9 trades; no real customer messages were used. 82/200 eval rows are near-dupes of train — the deduped split (87.3% → 100%) and the hand-written probes (80.8% → 96.2%) are the honest read.
- **SOP rules are supplied in the prompt** (never trained in). The tune teaches behaviour: obey the block, mirror language, escalate correctly, never invent prices/times.
- **Known miss (1/26 probes):** a normal piano-move SMS gets escalated.
- **Tone is template-ish.** 4B model; every reply is a draft for a human to approve before sending.
- Not legal, migration or financial advice; not a replacement for a real front desk.

## Reproduce

```sh
python3.12 scripts/generate_dataset.py --out data --seed 20261218   # 1,200 train / 200 eval
python3 scripts/make_human_probes.py                                # 26 probes
python3 scripts/run_eval.py --model … --adapter-path adapters --eval data/eval.jsonl --out preds/tuned_eval.jsonl
python3 scripts/score_predictions.py --eval data/eval.jsonl --preds preds/tuned_eval.jsonl
```

mlx-lm 0.32.2 · mlx 0.33.0 · seed 42 · config in `train_config.yaml`.
