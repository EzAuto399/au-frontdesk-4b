# Posts — X thread + LinkedIn (v0.1.1 audited release)

Numbers from `report_compare.md` (19 Dec 2026, direct escalation scorer). Attach `docs/benchmark.png` to tweet 1 and the LinkedIn post.
Tone: first public fine-tune, transparent about both what worked and what broke. No hype.

## X thread (5 posts)

1/ First public fine-tune — and an honest post-mortem on what worked vs what broke.

I tuned a 4B open model (Qwen3-4B-Instruct-2507, 4-bit MLX LoRA) to draft front-desk replies for AU small businesses from their own SOP.

Weights + dataset + audited scorer (Apache-2.0) 🧵

[attach docs/benchmark.png]

2/ How it works: pass a COMPANY block + SOP/rubric (must_do / must_not / escalate_if / tone) + customer message (SMS/email/form, EN or 中文) at call time.

Output = one plain reply draft for a human to approve. Rules stay in the prompt, not trained into weights.

3/ Audited numbers (greedy decoding, same prompt, direct escalation check = phone present & no booking link):

• Synthetic validation (200): 82.5% → 96.0%
• Deduped validation (118): 83.9% → 96.6%
• Hand-written probes (26): 61.5% → 96.2%
• Direct escalation (29 val rows): 31.0% → 72.4% (probes: 0/6 → 6/6)
• Chinese enquiries (15): 0/15 → 14/15
• Qwen3.5-4B zero-shot (same prompt): 82.5% val / 76.9% probes — newer base alone doesn't close the gap

4/ What broke (and why I'm sharing it):

• Training 2 epochs on 3 rigid Python templates caused template collapse — tone/empathy regressed on EN complaints & emergencies
• 2 flooding emergencies missed escalation; 1 normal piano move got falsely escalated
• Generator injected "$99" / "tomorrow morning" when toggles were off (5 tuned val replies copied that)
• Eval = validation split from the same generator

5/ Model: huggingface.co/clawconnect/au-frontdesk-4b-lora
Data: huggingface.co/datasets/clawconnect/au-frontdesk-4b-data
Code: github.com/EzAuto399/au-frontdesk-4b

v0.2 next: frontier teacher-distilled natural replies + verifier filtering + unseen-business test set + blind A/B eval. Drop your hardest AU customer message to add to the v0.2 test set.

## LinkedIn (single post)

First public fine-tune — sharing both the results and the honest audit of what broke.

I fine-tuned Qwen3-4B-Instruct-2507 (4-bit MLX LoRA) to draft customer replies for Australian small businesses conditioned on their own SOP. The rules live in the prompt at runtime; the model only writes the reply draft for a human to approve.

Audited automated results (same prompt, greedy decoding, direct escalation checks):
• Synthetic validation (200 scenarios): 82.5% → 96.0%
• Deduped validation (118, no near-dupe in train): 83.9% → 96.6%
• Hand-written probes (26 unseen messages): 61.5% → 96.2%
• Direct escalation (phone included, no booking link): 31.0% → 72.4% on validation (0/6 → 6/6 on probes)
• Chinese enquiries: 0/15 → 14/15 (base replied to every Chinese message in English)
• Qwen3.5-4B zero-shot, same prompt: 82.5% validation, 76.9% probes, 65.5% escalation, 2/15 Chinese — a newer base alone doesn't close the gap

What our pre-promotion audit caught (and what v0.2 fixes):
• Template collapse: 2 epochs on rigid Python templates hurt empathy/naturalness on English complaints and emergencies compared to base
• Escalation misses: 8/29 validation escalate rows missed the phone (including 2 flooding emergencies), and 1/26 probes falsely escalated a normal piano move
• Contradictory synthetic rows: the v0.1 generator injected "$99" / "tomorrow morning" when those toggles were off (5 tuned validation replies repeated them)
• Evaluation hygiene: validation matched `valid.jsonl` from the same generator, and no blind pairwise human score was run

Everything is open (Apache-2.0) — model, dataset, and the corrected scorer:
• Model: https://huggingface.co/clawconnect/au-frontdesk-4b-lora
• Dataset: https://huggingface.co/datasets/clawconnect/au-frontdesk-4b-data
• Code: https://github.com/EzAuto399/au-frontdesk-4b

Building v0.2 next with diverse teacher-distilled data, strict verifier filtering, an unseen-business test set, and blind A/B evaluation. If you run an AU small business, what's the trickiest customer enquiry you get?
