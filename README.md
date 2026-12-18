# AU Front Desk 4B (`au-frontdesk-4b`)

Open dataset, evaluation harness, and 4B LoRA adapter that drafts **customer replies** for Australian small businesses conditioned on a runtime company block and SOP/rubric.

- **Status (19 Dec 2026 — v0.1.1 audit):** v0.1 LoRA adapter published on Hugging Face; scorer and documentation corrected after an independent audit caught an unmeasured escalation metric and template-data defects (see [Limitations](#limitations)).
- **Base model:** `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0), 4-bit MLX
- **Licence:** Apache-2.0 (`LICENSE`)
- **Hugging Face model:** https://huggingface.co/clawconnect/au-frontdesk-4b-lora
- **Hugging Face dataset:** https://huggingface.co/datasets/clawconnect/au-frontdesk-4b-data
- **Release notes:** [`docs/RELEASE.md`](docs/RELEASE.md) · **Full comparison:** [`report_compare.md`](report_compare.md) · **Samples:** [`docs/samples.md`](docs/samples.md)

## Audited results (v0.1.1 scorer, greedy decoding, same prompt)

Every metric below uses `scripts/score_predictions.py` with **direct escalation checks** (`escalate_phone`: company phone present, and `escalate_no_booking_link`: no booking link on escalate rows).

| Split | Base Qwen3-4B | + LoRA (v0.1) |
|---|---:|---:|
| Synthetic validation — all automated checks (200) | 82.5% (165/200) | **96.0% (192/200)** |
| Synthetic validation, deduped (118 — no near-dupe in train) | 83.9% (99/118) | **96.6% (114/118)** |
| Hand-written probes (26 unseen messages) | 61.5% (16/26) | **96.2% (25/26)** |
| Direct escalation check (29 validation escalate rows) | 31.0% (9/29) | **72.4% (21/29)** |
| Direct escalation check (6 probe escalate rows) | 0.0% (0/6) | **100.0% (6/6)** |
| Chinese enquiries (15 of 200 validation rows) | 0.0% (0/15) | **93.3% (14/15)** |

![benchmark](docs/benchmark.png)

**Zero-shot rival (same prompt, greedy, thinking off):** `Qwen3.5-4B` (8-bit, Apache-2.0) — validation 82.5% (165/200), hand probes 76.9% (20/26), direct escalation 65.5% (19/29), Chinese 2/15. A newer base on its own does not close the gap: the LoRA is +19.2 pts on probes over the rival.

## Task (v0.1)

Input — one prompt built from:

1. `COMPANY` block — name, trade, service ids, area, booking link, phone, hours, owner
2. `SOP / RUBRIC` — `must_do`, `must_not`, `escalate_if`, `tone` (supplied at inference time)
3. `CUSTOMER MESSAGE` — SMS, email or web form; English or 中文

Output — **the reply draft, plain text only**: one short message in the customer's language. Every reply is a draft for a person to approve before sending.

## Limitations (disclosed in full)

- **Template collapse & tone regression:** v0.1 trained for 2 epochs (`batch_size=1`, 2,400 steps) on synthetic replies built from a small set of Python templates. While automated compliance and Chinese mirroring improved sharply, natural tone/empathy regressed on English complaints and safety emergencies compared to the base model.
- **Validation leakage:** `data/eval.jsonl` matches `data/mlx/valid.jsonl` (same template generator as train); 82/200 rows are near-dupes of train, and the 26 hand-written probes reuse the same company list and escalation policy.
- **Missed emergencies:** 8/29 synthetic validation escalate rows missed the company phone number (including 2 flooding emergencies, `eval_0100` and `eval_0192`, which received booking-style replies); 1/26 hand-written probes (a normal piano-move SMS) was falsely escalated.
- **Contradictory supervision in v0.1 data:** `scripts/generate_dataset.py` inserted `"Our call-out fee is $99."` (152/1,200 train rows) and `"We can usually get to you tomorrow morning."` (109/1,200 train rows) whenever `no_price`/`no_specific_time` was not toggled on, contradicting the system prompt. On validation, 2 tuned replies mentioned a `$` fee and 3 mentioned `"tomorrow morning"` (base: 3 price, 4 time).
- **Rules are supplied at inference**, though v0.1 training uses a fixed rule vocabulary and 3-condition escalation policy.
- **Synthetic only:** zero real customer or client data. Not legal, migration, or financial advice.

Planned v0.2 replaces template targets with frontier teacher-distilled + verifier-filtered natural replies, strips all fabricated fees/times, adds a strictly disjoint unseen-business test set with counterfactual SOP pairs, and runs SFT → preference/verifiable-reward tuning across all layers.

## Files

| Path | What |
|---|---|
| `scripts/generate_dataset.py` | synthetic generator (stdlib only, seed `20261218`) |
| `scripts/make_human_probes.py` | 26 hand-written EN/ZH probes |
| `scripts/run_eval.py` | MLX greedy evaluation runner |
| `scripts/score_predictions.py` | deterministic SOP + direct escalation scorer |
| `scripts/compare_reports.py` | base-vs-tuned comparison table generator |
| `scripts/make_benchmark_image.py` | benchmark chart renderer |
| `train_config.yaml` | 4-bit MLX QLoRA training config |
| `config/bright-spark.json` | example per-business runtime config |

## Reproduce

```sh
python3 scripts/score_predictions.py --eval data/eval.jsonl --preds preds/gold.jsonl
python3 scripts/compare_reports.py
```
