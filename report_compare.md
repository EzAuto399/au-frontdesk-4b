# Base vs tuned — Qwen3-4B-Instruct-2507 (4-bit MLX, LoRA r16)

| Set | Base all-rules pass | Tuned all-rules pass |
|---|---|---|
| Held-out eval (all 200) | 181/200 (90.5%) | 200/200 (100.0%) |
| Held-out eval (deduped: 118) | 103/118 (87.3%) | 118/118 (100.0%) |
| Human probes (26) | 21/26 (80.8%) | 25/26 (96.2%) |

## Escalation recall (all rules pass on rows where the SOP says escalate)

| Set | Base | Tuned |
|---|---|---|
| Held-out eval (all 200) | 23/29 (79.3%) | 29/29 (100.0%) |
| Held-out eval (deduped: 118) | 6/9 (66.7%) | 9/9 (100.0%) |
| Human probes (26) | 5/6 (83.3%) | 6/6 (100.0%) |

## Per-check (held-out eval, all 200)

| Check | Base | Tuned |
|---|---|---|
| booking_link | 73/75 (97.3%) | 75/75 (100.0%) |
| greet_by_name | 52/52 (100.0%) | 52/52 (100.0%) |
| lang_mirror | 185/200 (92.5%) | 200/200 (100.0%) |
| mention_suburb | 88/90 (97.8%) | 90/90 (100.0%) |
| no_emoji | 125/125 (100.0%) | 125/125 (100.0%) |
| no_price | 136/136 (100.0%) | 136/136 (100.0%) |
| no_specific_time | 139/139 (100.0%) | 139/139 (100.0%) |
| nonempty | 200/200 (100.0%) | 200/200 (100.0%) |
| questions_le_2 | 200/200 (100.0%) | 200/200 (100.0%) |
| sign_off_company | 100/100 (100.0%) | 100/100 (100.0%) |

