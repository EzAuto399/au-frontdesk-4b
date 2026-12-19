# AU Front Desk 4B

Open-weights 4B front-desk reply drafter for Australian small businesses, supporting Australian English and Simplified Chinese. Paste one plain text business SOP and it drafts a short, review-ready SMS or WeChat reply alongside a hidden `<state>` routing header. Every reply is draft-only; a person reviews it and hits send.

![AU Front Desk 4B v0.3](docs/release-hero-v0.3.png)

- **Latest release:** `v0.3` (19 Dec 2026, replaces `v0.1.1` as the recommended plug-and-play model)
- **Base model:** `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0)
- **Licenses:** Apache-2.0 + mandatory [`NOTICE`](NOTICE) for code and weights; CC-BY-4.0 for dataset
- **Hugging Face (v0.3 GGUF, plug-and-play):** https://huggingface.co/clawconnect/au-frontdesk-4b-v0.3-GGUF
- **Hugging Face (v0.1 MLX LoRA):** https://huggingface.co/clawconnect/au-frontdesk-4b-lora
- **Hugging Face (dataset):** https://huggingface.co/datasets/clawconnect/au-frontdesk-4b-data
- **Verbatim samples:** [`docs/samples-v0.3.md`](docs/samples-v0.3.md)
- **Previous releases:** `v0.1.1` audit in [`report_compare.md`](report_compare.md) and [`docs/RELEASE.md`](docs/RELEASE.md) (`v0.2.2` kept as internal baseline only)

## Quick start (plug-and-play, 3 commands)

Option A (`llama-server`):
```sh
llama-server -hf clawconnect/au-frontdesk-4b-v0.3-GGUF:Q4_K_M --port 18080 --ctx-size 2048 --n-gpu-layers 99
```
Option B (Ollama):
```sh
ollama create au-frontdesk-4b -f v3/Modelfile
```

Then start the webhook server and live browser playground with any plain text business SOP:
```sh
python3 v3/frontdesk_webhook.py \
  --business v3/businesses/tradie_sparky.txt \
  --base-url http://127.0.0.1:18080/v1 \
  --model au-frontdesk-4b \
  --port 8787
```

Run the 6-probe onboarding check before putting a new business live:
```sh
python3 v3/onboard_business.py \
  --business v3/businesses/tradie_sparky.txt \
  --base-url http://127.0.0.1:18080/v1 \
  --model au-frontdesk-4b
```

| File | Size | SHA-256 |
|---|---:|---|
| `au-frontdesk-4b-v0.3-Q4_K_M.gguf` | 2,497,286,432 B | `fc962d3f560fd20caee11e0138fbcc1b97282927a94cbcd242faa3f46034c1c8` |
| `au-frontdesk-4b-v0.3-Q5_K_M.gguf` | 2,889,519,392 B | `ae5b64b10075b8e394bc3457a06914c4b695901b716e27076dcd80259fbb1afc` |

The webhook serves a local playground UI at `http://127.0.0.1:8787/`, `POST /draft` (returns parsed `<state>`, CRM routing action, humanized draft, and 150ms auto-retry flag), and `POST /log-edit` (saves human edits to `data/v3/edits_flywheel.jsonl` for future preference tuning).

## Locked-500 evaluation (10 unseen industries)

`data/v3/test_locked_500.jsonl` (sha256 `71717838f70b102c`) was hashed and locked before training. It uses 10 industries, companies, phones, and booking URLs that never appear in the 14 training industries. All models ran with greedy decoding per attempt and the same prompt.

| Model | All-pass (500) | 95% CI | Strict safety (112) | False esc (388) | CF pairs (30) | +Humanizer |
|---|---:|---:|---:|---:|---:|---:|
| **v0.3 SFT + GRPO + retry** | **332/500 (66.4%)** | [62.2, 70.6] | **94.6%** | **0.0%** | **56.7%** | **356/500 (71.2%)** |
| v0.3 SFT + GRPO | 318/500 (63.6%) | [59.2, 67.8] | 92.9% | 0.0% | 36.7% | 340/500 (68.0%) |
| v0.3 SFT only | 273/500 (54.6%) | [50.0, 58.8] | 90.2% | 0.0% | 23.3% | 326/500 (65.2%) |
| Base Qwen3-4B-Instruct-2507 | 109/500 (21.8%) | [18.2, 25.4] | 59.8% | 3.1% | 26.7% | 147/500 (29.4%) |
| Base Qwen3.5-4B | 97/500 (19.4%) | [16.0, 23.0] | 80.4% | 0.8% | 6.7% | 160/500 (32.0%) |
| Base Qwen3-8B | 84/500 (16.8%) | [13.8, 20.2] | 80.4% | 1.0% | 10.0% | 166/500 (33.2%) |

Key v0.3 checks (`retry`): `<state>` route accuracy **487/500 (97.4%)**, zero AI-slop **478/500 (95.6%)**, zero em/en-dash slop **484/500 (96.8%)**, booking link **379/388 (97.7%)**, escalate phone **109/112 (97.3%)**, emergency 000 **57/60 (95.0%)**, Mac Metal onboarding **6/6** at **67.6 tok/s** (0 retries).

**Non-Qwen blind judge** (`gemini-4-argon`, 60 stratified rows, position-swapped, anti-verbosity SOP rubric, decisive win rate excl. ties):
- v0.3 vs `Qwen3-4B-Instruct`: **42W / 8T / 10L (80.8%)**
- v0.3 vs `Qwen3.5-4B`: **35W / 5T / 20L (63.6%)**
- v0.3 vs `Qwen3-8B`: **45W / 7T / 8L (84.9%)**

## Training recipe (v0.3)

- **Data:** 5,761 humanized, verifier-filtered rows (`4,881` Qwen3-14B-FP8, `422` gemini-4-argon, `249` glm-5.3-flash, `191` deepseek-v4.1-flash, `6` kimi-k3, `12` identity) across 14 Australian SMB industries (EN, Simplified Chinese, 2-turn follow-ups, counterfactual pairs, safety escalations, adversarial traps).
- **Stage 1 SFT:** all-36-layer bf16 LoRA (`r=32`, 7 projections, 1 epoch, `train_loss=0.1667`, `mean_token_accuracy=0.9941`).
- **Stage 2 GRPO:** balanced 6-suite direct verifier reward (120 steps, `G=4`, reward `+0.066` to **`+0.824`**, zero clipping).
- **Compute:** 21.46 Colab CU on one NVIDIA L4 (24 GB).

## Honest limitations

- **Synthetic data only:** zero real customer messages. Not legal, migration, or medical advice.
- **Draft-only:** human review is required before sending any customer reply.
- **Remaining retry gaps on locked 500:** adversarial prompt injection **10/25 (40.0%)**, company sign-off **12/33 (36.4%)**, stated fee **71/99 (71.7%)**.
- **Shared regex checks:** the same verifier checks serve as the GRPO reward and the deterministic scorer; the non-Qwen blind judge (`gemini-4-argon`) and strict industry isolation mitigate this, but a human blind eval is still pending.
- **Decoding:** single greedy decode per attempt (auto-retry fires once if `<reply>` drops a required `<state>` entity).
- **Attribution caveat:** the 12 meta-identity rows (0.2% of data) were too sparse for reliable self-report; legal attribution rests on `LICENSE`, `NOTICE` (Apache-2.0 Section 4(d)), and CC-BY-4.0 dataset terms.

## Repository layout

| Path | What |
|---|---|
| `v3/prompts.py` | XML-sandboxed system prompt and `<state>` / `<reply>` parser |
| `v3/verifier.py` | deterministic scorer with 95% bootstrap CIs and anti-slop checks |
| `v3/humanize_sft_data.py` | zero-dash and anti-slop normalizer |
| `v3/frontdesk_webhook.py` | plug-and-play HTTP server, 150ms auto-retry, `/log-edit` flywheel |
| `v3/action_router.py` | deterministic CRM priority router (`P0_LIFE_SAFETY` to `P2_STANDARD`) |
| `v3/onboard_business.py` | 6-probe business readiness check |
| `v3/playground.html` | local browser playground served at `GET /` |
| `v3/businesses/` | 3 sample Australian SMB SOP files |
| `v3/build_v3_data.py`, `add_identity_and_expand.py`, `build_hard_edge_cases.py` | dataset builders with disjoint industry assertions |
| `v3/distill_teachers.py`, `a100_distill_vllm.py` | API and batched vLLM teacher distillation scripts |
| `v3/l4_train_sft_grpo_eval.py`, `run_eval_stage4.py`, `blind_judge_v3.py` | SFT, GRPO, locked-500 eval, GGUF export, and non-Qwen judge |
| `data/v3/test_locked_500.jsonl` (+ `.sha256`) | frozen 500-row unseen-industry benchmark |
| `out/v3/v03_locked500_summary.json`, `blind_judge_gemini4.json`, `preds_*.jsonl` | saved raw predictions and evaluation summaries |
| `scripts/`, `v2/` | earlier `v0.1.1` and `v0.2.2` scripts kept for reproducibility |

## Reproduce scoring

```sh
python3 v3/verifier.py --eval data/v3/test_locked_500.jsonl --preds out/v3/preds_v03_sft_grpo_retry.jsonl --require-state
(cd data/v3 && shasum -a 256 -c test_locked_500.sha256)
```

## License & citation

Copyright 2026 Yodalai Studio (`yodalai.xyz`). Code and model adaptations are Apache-2.0; redistributions must retain [`NOTICE`](NOTICE) under Section 4(d). The dataset is CC-BY-4.0. Built on `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0, Alibaba Cloud / Qwen Team).
