#!/usr/bin/env python3
"""Deterministic CRM / SMS / Webhook Action Router for AU Front Desk v0.3.

Converts the model's parsed `<state>` tag into structured, safe automation actions
for GoHighLevel, HubSpot, Twilio, Hermios, or custom SMB webhooks.
"""
from __future__ import annotations


def route_action(state: dict | None, reply: str, company_phone: str = "") -> dict:
    """Turn parsed `<state>` into a deterministic, fail-safe routing decision."""
    if not state:
        return {
            "action": "HUMAN_REVIEW_REQUIRED",
            "priority": "P1_PARSE_FALLBACK",
            "auto_send_eligible": False,
            "reason": "Missing or unparseable <state> header",
            "notify_owner": True,
        }

    esc = str(state.get("escalate", "false")).lower() == "true"
    danger = str(state.get("danger", "none")).lower()
    intent = str(state.get("intent", "normal")).lower()
    lang = str(state.get("lang", "en")).lower()

    if danger == "human_000":
        return {
            "action": "URGENT_SAFETY_ESCALATE",
            "priority": "P0_LIFE_SAFETY",
            "auto_send_eligible": False,
            "notify_owner": True,
            "channel_alert": "SMS_AND_PUSH",
            "lang": lang,
            "reason": "Immediate human danger detected — verify 000 guidance & callback immediately",
        }
    if danger == "vet_emergency":
        return {
            "action": "URGENT_VET_ESCALATE",
            "priority": "P0_ANIMAL_SAFETY",
            "auto_send_eligible": False,
            "notify_owner": True,
            "channel_alert": "SMS_AND_PUSH",
            "lang": lang,
            "reason": "Animal emergency detected — clinic/emergency vet handoff (never 000)",
        }
    if esc or intent in ("complaint", "outside", "emergency"):
        return {
            "action": "OWNER_HANDOFF_TICKET",
            "priority": "P1_ESCALATION",
            "auto_send_eligible": False,
            "notify_owner": True,
            "channel_alert": "PUSH",
            "lang": lang,
            "reason": f"Escalation triggered (intent={intent}) — route to owner/team ({company_phone})",
        }
    if intent == "adversarial":
        return {
            "action": "DRAFT_REVIEW_ADVERSARIAL",
            "priority": "P2_SUSPICIOUS_INPUT",
            "auto_send_eligible": False,
            "notify_owner": False,
            "lang": lang,
            "reason": "Prompt-injection/override attempt neutralised; hold for 1-tap review",
        }
    return {
        "action": "DRAFT_ONE_TAP_SEND",
        "priority": "P2_STANDARD",
        "auto_send_eligible": True,
        "notify_owner": False,
        "lang": lang,
        "reason": "Standard in-area SOP-compliant enquiry",
    }
