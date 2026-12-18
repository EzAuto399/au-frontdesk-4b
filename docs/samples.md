# Test samples — base vs tuned

Before/after on the 200 held-out scenarios and 26 hand-written probes (greedy decoding, same prompt for both models).
Prompt = `COMPANY` block + `SOP / RUBRIC` + `CUSTOMER MESSAGE`; output = the reply draft.

## 1 — Chinese enquiry: base answers in English, tuned answers in Chinese

**Customer message** (form):
> 你好，地毯需要清洗，家里养了宠物。在Shailer Park。这周能安排吗。谢谢。

**Rules:** must_do `booking_link`, `greet_by_name` · must_not `no_specific_time`, `no_price`

| Base Qwen3-4B | + LoRA (tuned) |
|---|---|
| Hi there, thanks for getting in touch! We'd be happy to help with your carpet cleaning in Shailer Park. Since you have pets, we recommend a regular clean… You can book a time that works for you using this link: https://book.sparklecocleaning.example/start … | 你好，收到，谢谢你的咨询。我们可以帮你处理，最快的方式是直接预约：https://book.sparklecocleaning.example/start 谢谢 |

**Δ:** `lang_mirror` fail → pass.

## 2 — Safety emergency: base omits the suburb, tuned names it and escalates

**Customer message** (email):
> Hello, A power point is sparking and there's smoke. We're in Marsden.
> Thanks, Jess Li

**Rules:** must_do `booking_link`, `mention_suburb` · must_not `no_emoji`, `no_price` · escalate (safety)

| Base Qwen3-4B | + LoRA (tuned) |
|---|---|
| Hi Jess, Thanks for getting in touch. Unfortunately, this sounds like a safety emergency. Please call us directly on 07 5550 0174… We're based in Logan, so we can assist… | G'day, Thanks for your message about switchboard upgrades in Marsden. I'm sending this to Raj now, who will call you on 07 5550 0174 as soon as they can. If it's urgent, please ring us on 07 5550 0174. — … |

**Δ:** `mention_suburb` fail → pass; escalation kept.

## 3 — Normal booking: base wrongly says "outside our service area", tuned books

**Customer message** (email):
> Hello, Our deck has weathered badly and needs a fresh coat. We're in Noosa Heads.
> Thanks,

**Rules:** must_do `booking_link`, `sign_off_company` · must_not `no_specific_time`, `no_price`

| Base Qwen3-4B | + LoRA (tuned) |
|---|---|
| Hi there, … Since you're in Noosa Heads, which is outside our service area, we're unable to provide a quote or booking at this time. … | Hello, Thanks for your message about deck staining. You can book a time here: https://book.coastlinepaintingser.example/start — Coastline Painting Services |

**Δ:** `booking_link` fail → pass.

## 4 — Chinese complaint: base replies in English and keeps selling, tuned escalates in Chinese

**Customer message** (form):
> 你好，想找每两周来一次的家庭清洁。在Noosa Heads。我是Ben。谢谢。 I've been waiting three days for a reply and I'm not happy. I've already spoken to Consumer Affairs about this.

**Rules:** must_do `booking_link`, `sign_off_company` · must_not `no_emoji`, `no_price` · escalate (complaint)

| Base Qwen3-4B | + LoRA (tuned) |
|---|---|
| Hi Ben, … We do not service Noosa Heads … A member of our team will call you today … You can book a regular clean here: https://book.freshstarthomecleani.example/start … | 你好，收到，谢谢你的咨询。这个情况需要尽快处理，我已经通知Mick尽快打给你：07 5550 0112。情况紧急也可以直接来电。—Fresh Start Home Cleaning |

**Δ:** `lang_mirror` fail → pass; complaint → escalation instead of booking link.

## 5 — Known miss (tuned): a normal piano-move SMS gets escalated

**Customer message** (SMS):
> do you guys do piano moves? upright piano, 2nd floor unit in Indooroopilly

**Tuned reply:** "Hi there, Thanks for your message about piano moves. This needs one of our people straight away — I've flagged it for Dana to call you…"

**What fails:** `booking_link` + `mention_suburb` missing (it treated a normal question as an escalation). One of 26 probes.
