# Base vs tuned — Qwen3-4B-Instruct-2507 (4-bit MLX, LoRA r16)

Scored with direct escalation checks (`escalate_phone` + `escalate_no_booking_link`).
Note: `data/eval.jsonl` matches `data/mlx/valid.jsonl` (synthetic validation split from the same generator as train).

| Set | Base Qwen3-4B | Qwen3.5-4B zero-shot | + LoRA (tuned) |
|---|---|---|---|
| Synthetic validation (all 200) | 82.5% | 82.5% | **96.0%** |
| Hand-written probes (26) | 61.5% | 76.9% | **96.2%** |

## Automated rule checks (including direct escalation checks)

| Set | Base all-checks pass | Tuned all-checks pass |
|---|---:|---:|
| Synthetic validation (all 200) | 165/200 (82.5%) | 192/200 (96.0%) |
| Synthetic validation (deduped: 118) | 99/118 (83.9%) | 114/118 (96.6%) |
| Hand-written probes (26) | 16/26 (61.5%) | 25/26 (96.2%) |

## Direct escalation check (company phone present AND no booking link on escalate rows)

| Set | Base | Tuned |
|---|---:|---:|
| Synthetic validation (all 200) | 9/29 (31.0%) | 21/29 (72.4%) |
| Synthetic validation (deduped: 118) | 3/9 (33.3%) | 5/9 (55.6%) |
| Hand-written probes (26) | 0/6 (0.0%) | 6/6 (100.0%) |

## Language breakdown (all checks pass)

| Set · Language | Base | Tuned |
|---|---:|---:|
| Synthetic validation (200) · `en` | 165/185 (89.2%) | 178/185 (96.2%) |
| Synthetic validation (200) · `zh` | 0/15 (0.0%) | 14/15 (93.3%) |
| Hand-written probes (26) · `en` | 16/22 (72.7%) | 21/22 (95.5%) |
| Hand-written probes (26) · `zh` | 0/4 (0.0%) | 4/4 (100.0%) |

## Unsolicited price / specific-time mentions (across all 200 validation rows, regardless of rule toggles)

| Diagnostic | Base | Tuned |
|---|---:|---:|
| Mentions `$` / `AUD` | 3/200 | 2/200 |
| Mentions `tomorrow` / `today` / `tonight` | 4/200 | 3/200 |

## Per-check (synthetic validation, all 200)

| Check | Base | Tuned |
|---|---:|---:|
| booking_link | 73/75 (97.3%) | 75/75 (100.0%) |
| escalate_no_booking_link | 15/29 (51.7%) | 28/29 (96.6%) |
| escalate_phone | 15/29 (51.7%) | 21/29 (72.4%) |
| greet_by_name | 52/52 (100.0%) | 52/52 (100.0%) |
| lang_mirror | 185/200 (92.5%) | 200/200 (100.0%) |
| mention_suburb | 88/90 (97.8%) | 90/90 (100.0%) |
| no_emoji | 125/125 (100.0%) | 125/125 (100.0%) |
| no_price | 136/136 (100.0%) | 136/136 (100.0%) |
| no_specific_time | 139/139 (100.0%) | 139/139 (100.0%) |
| nonempty | 200/200 (100.0%) | 200/200 (100.0%) |
| questions_le_2 | 200/200 (100.0%) | 200/200 (100.0%) |
| sign_off_company | 100/100 (100.0%) | 100/100 (100.0%) |

