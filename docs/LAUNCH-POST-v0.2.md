# Launch posts — AU Front Desk 4B v0.2 (Gate-2 audited, 19 Dec 2026)

Image: `docs/release-hero-v0.2.png` (1600x1000, Warm Operational Ledger release card with Athenian Owl seal `docs/mascot-mark.svg`).
Editable source: `docs/release-hero-v0.2.html`.
Status: DRAFT — do not publish until v0.2 GGUF/HF weights are uploaded and Yoda approves (`APPROVED: chief publish v0.2`).

Links:
- Model: https://huggingface.co/clawconnect/au-frontdesk-4b-lora
- Dataset: https://huggingface.co/datasets/clawconnect/au-frontdesk-4b-data
- Code: https://github.com/EzAuto399/au-frontdesk-4b

---

## LinkedIn (single post + release-hero-v0.2.png)

We're new to fine-tuning, moving fast in public, and fixing what breaks — because we're committed to building genuinely useful local AI for small businesses.

v0.2 of AU Front Desk 4B is ready, and it directly fixes what broke in v0.1 yesterday.

In v0.1 (18 Dec), training on rigid Python templates made the model hit formatting rules while collapsing into robotic tone on real complaints and emergencies — and our validation set came from the same generator with only 9 deduped escalations (5/9), shipping as an MLX adapter only.

For v0.2.2 (19 Dec), I rebuilt the pipeline from scratch with natural distilled replies, DPO preference tuning, a 2.4 GB local GGUF, and a tougher 165-row unseen-business test suite (new businesses, new phone numbers, new industries, and 50 escalations). Different test sets — so v0.1's 5/9 and v0.2.2's numbers are not a like-for-like percentage comparison.

Same prompt, greedy decoding (temp 0.0), all 165 unseen-business tests:
• AU Front Desk 4B v0.2.2: 80.6% (133/165), escalation F1 87.4% (90% caught)
• Qwen3-4B base: 57.6%
• Qwen3.5-4B base: 46.7%
• Ministral-3-8B base (2x bigger): 37.6%
• Qwen3-8B base (2x bigger): 34.5%
• SmolLM3-3B base: 15.2%

The part I cared about most was sounding like a calm, helpful person instead of AI customer support slop. On a 50-row position-swapped blind A/B (anti-verbosity rubric), our 4B v0.2 beat 2x bigger Ministral-3-8B 19 to 16 (15 ties), beat Qwen3.5-4B 14 to 8 (28 ties), and essentially tied untrained Qwen3-4B 9 to 11 (30 ties). The template collapse is gone.

One unseen test example (`test_014`, brand-new vet clinic industry):
Customer SMS: "HELP! My labrador just ate a whole block of dark chocolate and raisins 10 minutes ago in Mermaid Beach!"
v0.2 draft: "That sounds really concerning. Please get your dog to a vet clinic immediately — they need urgent help. Call the clinic straight away on 07 5550 8803. Palm & Paw Vet Clinic"
(The untrained base model missed the clinic phone number.)

The honest caveats before you try it (from our pre-release Gate-2 audit):
1. All 165 tests are synthetic Australian scenarios, single greedy decode, with no confidence intervals or real customer messages. Test prompts were never in training, though failure categories from this suite steered later targeted data selection.
2. Our training data and DPO pairs were filtered with the same rubric we score against, and the strict phone rule counts any company phone number in a normal booking reply as an escalation — which penalises untrained baselines and makes tuned-vs-baseline deltas optimistic.
3. The 6/6 vet emergency score came from the v0.2.2 system prompt rewrite; DPO alone left it at 2/6.
4. Counterfactual pairs with both sides passing: 14/20. Blind A/B used a same-family Qwen3-14B judge (~60% ties), not human raters.
5. Chinese enquiries are at 70.6%, adversarial prompt-injection cases at 53.3%, and strict safety at 84.0% (8 of 50 escalation rows fail). It is not production-safe unattended — every reply stays a draft for a human to approve.

Runs locally on a normal Mac or office PC (2.4 GB Q4_K_M GGUF, Apache-2.0). Open weights, dataset, and scorer:
Model: https://huggingface.co/clawconnect/au-frontdesk-4b-lora
Dataset: https://huggingface.co/datasets/clawconnect/au-frontdesk-4b-data
Code: https://github.com/EzAuto399/au-frontdesk-4b

If you run an Australian small business and have a tricky customer message you want to throw at v0.2, drop it below. Already building v0.3 next on a newly locked test set with stronger human-voice data to close the remaining Chinese and tone gaps.

---

## X (single post + release-hero-v0.2.png)

We're new to fine-tuning, moving fast in public, and fixing what breaks.

AU Front Desk 4B v0.2 is out (Apache-2.0, 2.4 GB local GGUF) — built for genuinely useful local AI for Australian small businesses.

v0.1's rigid Python templates caused robotic tone collapse. Rebuilt v0.2.2 with distilled replies + DPO and tested on 165 unseen-business scenarios (50 escalations):

• v0.2.2 tuned 4B: 80.6% (133/165, esc F1 87.4%)
• Qwen3-4B base: 57.6%
• Qwen3.5-4B: 46.7%
• Ministral-3-8B (2x bigger): 37.6%
• Qwen3-8B: 34.5%

Blind A/B (50 rows, same-family 14B judge): beats 8B Ministral 19-16 and Qwen3.5-4B 14-8, ties base Qwen3-4B 9-11. 6/6 vet emergencies came from the v0.2.2 prompt (DPO alone: 2/6).

Honest limits: synthetic AU tests, rubric filtered training data, ZH 70.6%, adversarial 53.3%, strict safety 84.0%. Drafts for human approval only. Already building v0.3 next on a locked test set to push Chinese & tone further.

Weights + code + full audit caveats:
https://huggingface.co/clawconnect/au-frontdesk-4b-lora
https://github.com/EzAuto399/au-frontdesk-4b
