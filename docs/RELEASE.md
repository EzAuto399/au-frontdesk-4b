# Introducing AU Front Desk 4B (v0.1 — Audited v0.1.1 Notes)

A 4B open-weights reply model for Australian small businesses. Give it a `COMPANY` block, an `SOP / RUBRIC` block, and a customer message (SMS, email, or web form — English or 中文), and it drafts the reply for a human to review and send.

- **Base:** `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0), 4-bit MLX
- **Method:** LoRA r16 · 16 layers · `q/k/v/o/gate/up/down` · 2 epochs (2,400 iters, batch 1) over 1,200 synthetic scenarios
- **Data:** synthetic generator (9 AU trades, EN/ZH) + 26 hand-written probes (no real customer data)
- **Licence:** Apache-2.0
- **Model:** https://huggingface.co/clawconnect/au-frontdesk-4b-lora
- **Dataset:** https://huggingface.co/datasets/clawconnect/au-frontdesk-4b-data
- **Code:** https://github.com/EzAuto399/au-frontdesk-4b

> **v0.1.1 audit correction (19 Dec 2026):** The initial v0.1 notes reported "100% escalation recall" using a proxy metric that did not directly verify escalation behaviour. We added direct escalation checks (`escalate_phone` + `escalate_no_booking_link`) to `scripts/score_predictions.py`, re-scored the exact saved v0.1 predictions, and updated every table and chart below.

## Results — automated checks (greedy decoding, same prompt for base and tuned)

| Split | Base Qwen3-4B | + LoRA (v0.1) |
|---|---:|---:|
| Synthetic validation — all automated checks (200) | 82.5% (165/200) | **96.0% (192/200)** |
| Synthetic validation, deduped (118 — no near-dupe in train) | 83.9% (99/118) | **96.6% (114/118)** |
| Hand-written probes (26 unseen messages) | 61.5% (16/26) | **96.2% (25/26)** |
| Direct escalation check — validation (29 escalate rows: phone & no link) | 31.0% (9/29) | **72.4% (21/29)** |
| Direct escalation check — probes (6 escalate rows: phone & no link) | 0.0% (0/6) | **100.0% (6/6)** |
| Chinese enquiries (15 of 200 validation rows) | 0.0% (0/15) | **93.3% (14/15)** |

**Zero-shot rival (same prompt, greedy, thinking off):** `Qwen3.5-4B` (8-bit) — validation **82.5%** (165/200), hand probes **76.9%** (20/26), direct escalation 65.5% (19/29), Chinese 2/15. A newer base model on its own does not close the gap: the LoRA is +19.2 pts on probes over the rival.

![benchmark](docs/benchmark.png)

Language breakdown on the 26 hand-written probes (all checks, including direct escalation):
- English probes: Base `16/22 (72.7%)` → Tuned `21/22 (95.5%)` (base failed all 5 English escalations; tuned passed all 5, with 1 false escalation on a normal piano move).
- Chinese probes: Base `0/4 (0.0%)` → Tuned `4/4 (100.0%)`.

Samples: [`docs/samples.md`](docs/samples.md). Full tables: [`report_compare.md`](report_compare.md).

## What the v0.1 fine-tune actually changed

- **Language mirror:** Base answered every Chinese enquiry in English (`0/15` validation, `0/4` probes). Tuned mirrored Chinese on `15/15` validation (`14/15` all-checks; 1 Chinese flood emergency missed escalation) and `4/4` probes.
- **Direct escalation format:** Base included the company phone *without* a booking link on `9/29` validation escalate rows and `0/6` probe escalate rows. Tuned reached `21/29 (72.4%)` on validation and `6/6` on probes.
- **Suburb & booking-link slips:** Fixed remaining `booking_link` (`73/75 → 75/75`) and `mention_suburb` (`88/90 → 90/90`) slips on synthetic validation.

## How to use it

```python
from mlx_lm import load, generate

model, tok = load("models/qwen3-4b-instruct-2507-4bit", adapter_path="adapters")
prompt = tok.apply_chat_template(messages, add_generation_prompt=True)
print(generate(model, tok, prompt=prompt, max_tokens=220))
```

Prompt shape: `SYSTEM_PROMPT` (in `scripts/generate_dataset.py`) → user message = `COMPANY` block · `SOP / RUBRIC` block · `CUSTOMER MESSAGE`. Returns plain reply text only.

## Honest limitations & known v0.1 defects

1. **Template collapse hurt tone & empathy.** Training 2 full epochs (`batch_size=1`, 2,400 steps) on synthetic replies from a small set of Python templates drove validation loss to `0.091` and made English replies robotic. On complaints and emergencies, the base model often sounded more empathetic even when it missed formatting rules. No blind human pairwise quality score was run for v0.1.
2. **Escalation gaps remain.** `8/29` validation escalate rows did not include the company phone (including two flooding emergencies, `eval_0100` and `eval_0192`, which received normal booking replies). On probes, `1/26` (a normal piano-move SMS) was falsely escalated.
3. **Validation is not an independent test split.** `data/eval.jsonl` matches `data/mlx/valid.jsonl` (same template generator as train; `82/200` near-dupes). The 26 hand-written probes reuse the same company list and fixed 3-condition escalation policy.
4. **Contradictory supervision on prices & times.** `scripts/generate_dataset.py` inserted `"Our call-out fee is $99."` (`152/1,200` train rows) and `"We can usually get to you tomorrow morning."` (`109/1,200` train rows) whenever `no_price`/`no_specific_time` was off, against the system prompt. On the 200 validation rows, `2` tuned replies mentioned a `$` fee and `3` mentioned `"tomorrow morning"` (base: `3` price, `4` time).
5. **Inference-time SOP scope.** Rules are supplied at inference, but v0.1 training uses a fixed rule vocabulary and escalation policy — generalisation to arbitrary new SOP rules is not yet proven.
6. Every reply is a **draft for a human to approve** before sending. Not legal, migration, or financial advice.

## Reproduce

```sh
python3.12 scripts/generate_dataset.py --out data --seed 20261218   # 1,200 train / 200 validation
python3 scripts/make_human_probes.py                                # 26 probes
python3 scripts/run_eval.py --model … --adapter-path adapters --eval data/eval.jsonl --out preds/tuned_eval.jsonl
python3 scripts/score_predictions.py --eval data/eval.jsonl --preds preds/tuned_eval.jsonl
python3 scripts/compare_reports.py
```

`mlx-lm 0.32.2` · `mlx 0.33.0` · `seed 42` · config in `train_config.yaml`.
