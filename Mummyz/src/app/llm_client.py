from __future__ import annotations

import json
import os
from typing import Any

import httpx

from app.schemas import Action, Intent, TriageOutput, Urgency


SYSTEM_PROMPT = """You are a Mumzworld customer-support triage assistant.
Return ONLY valid JSON and follow the schema exactly.
Rules:
- Use only evidence present in customer email + provided policy snippets.
- If evidence is weak, lower confidence and fill uncertainty_reason.
- If request is medical/safety, set requires_human=true and action=escalate.
- Write native-quality English and Arabic replies, not transliteration.
"""


class OpenRouterClient:
    def __init__(self) -> None:
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.model = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def _schema_hint(self) -> dict[str, Any]:
        return {
            "language": "en|ar|mixed",
            "intent": [i.value for i in Intent],
            "urgency": [u.value for u in Urgency],
            "recommended_action": [a.value for a in Action],
            "confidence": "float [0,1]",
            "uncertainty_reason": "string|null",
            "requires_human": "boolean",
            "customer_reply_en": "string",
            "customer_reply_ar": "string",
            "reasoning": "string",
            "evidence": [{"policy_id": "string", "quote": "string"}],
        }

    def infer(self, user_prompt: str) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Schema:\n{json.dumps(self._schema_hint())}\n\n{user_prompt}"},
            ],
        }
        with httpx.Client(timeout=40) as client:
            res = client.post(self.base_url, headers=headers, json=body)
            res.raise_for_status()
            text = res.json()["choices"][0]["message"]["content"]
        return json.loads(text)


class MockClient:
    """Deterministic fallback for offline/demo use."""

    def _extract_email(self, full_prompt: str) -> str:
        marker = "Customer email:\n"
        end_marker = "\n\nOrder context:"
        if marker in full_prompt and end_marker in full_prompt:
            start = full_prompt.index(marker) + len(marker)
            end = full_prompt.index(end_marker)
            return full_prompt[start:end].strip()
        return full_prompt

    def infer(self, user_prompt: str) -> dict[str, Any]:
        email_text = self._extract_email(user_prompt)
        p = email_text.lower()
        intent = Intent.other.value
        urgency = Urgency.medium.value
        action = Action.request_more_info.value
        conf = 0.58
        requires_human = False
        uncertainty = "Insufficient order-level details in the message."
        if "return" in p or "refund" in p or "ارجاع" in p or "استرداد" in p:
            intent = Intent.return_refund.value
            action = Action.refund.value
            conf = 0.78
            uncertainty = None
        if "exchange" in p or "replacement" in p or "استبدال" in p:
            intent = Intent.exchange.value
            action = Action.exchange.value
            conf = 0.8
            uncertainty = None
        if "cancel" in p or "الغاء" in p:
            intent = Intent.cancellation.value
            action = Action.request_more_info.value
            conf = 0.68
            uncertainty = None
        if (
            "baby has fever" in p
            or "rash" in p
            or "doctor" in p
            or "لا يتنفس" in p
            or "طفلي" in p
            or "حمى" in p
        ):
            intent = Intent.medical_safety.value
            urgency = Urgency.critical.value
            action = Action.escalate.value
            conf = 0.92
            uncertainty = None
            requires_human = True
        if "where is my order" in p or "tracking" in p or "order status" in p:
            intent = Intent.order_status.value
            urgency = Urgency.high.value
            action = Action.request_more_info.value
            conf = 0.74
            uncertainty = None
        if "charged twice" in p or "double charge" in p or "charged" in p:
            intent = Intent.payment_issue.value
            urgency = Urgency.high.value
            action = Action.escalate.value
            conf = 0.86
            uncertainty = None
            requires_human = True
        if len(email_text.strip()) < 12:
            intent = Intent.other.value
            urgency = Urgency.low.value
            action = Action.request_more_info.value
            conf = 0.4
            uncertainty = "Message is too short to classify safely."
            requires_human = False
        return TriageOutput(
            language="mixed",
            intent=intent,
            urgency=urgency,
            recommended_action=action,
            confidence=conf,
            uncertainty_reason=uncertainty if conf < 0.6 else None,
            requires_human=requires_human,
            customer_reply_en="Thanks for reaching out. We reviewed your request and will proceed based on our policy. If needed, we will ask for one extra detail and keep you updated.",
            customer_reply_ar="شكرا لتواصلك معنا. قمنا بمراجعة طلبك وسنتابع حسب السياسة المعتمدة. إذا احتجنا تفصيلا إضافيا واحدا سنتواصل معك مباشرة.",
            reasoning="Classification uses explicit keywords and policy cues in the provided message.",
            evidence=[{"policy_id": "policy_1", "quote": "Fallback evidence used in offline mode."}],
        ).model_dump()
