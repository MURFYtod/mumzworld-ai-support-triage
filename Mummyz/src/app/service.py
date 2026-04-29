from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.llm_client import MockClient, OpenRouterClient
from app.retrieval import PolicyRetriever
from app.schemas import Action, Intent, TriageOutput, Urgency


class TriageService:
    def __init__(self, data_dir: Path) -> None:
        self.retriever = PolicyRetriever(data_dir / "policy_docs.txt")
        self.real_client = OpenRouterClient()
        self.mock_client = MockClient()

    def _build_prompt(self, email_text: str, order_context: dict | None) -> str:
        chunks = self.retriever.retrieve(email_text, top_k=3)
        snippet_text = "\n\n".join([f"[{c.policy_id}] {c.text}" for c in chunks])
        return (
            f"Customer email:\n{email_text}\n\n"
            f"Order context:\n{json.dumps(order_context or {}, ensure_ascii=False)}\n\n"
            f"Relevant policy snippets:\n{snippet_text}\n\n"
            "Task: classify intent/urgency, pick recommended_action, set confidence, include uncertainty if low confidence, and draft customer replies in English and Arabic."
        )

    def _normalize_enum(self, value: Any, mapping: dict[str, str], default: str) -> str:
        if not isinstance(value, str):
            return default
        k = value.strip().lower().replace("-", "_").replace(" ", "_")
        return mapping.get(k, default)

    def _normalize_response(self, raw: dict[str, Any], email_text: str) -> dict[str, Any]:
        if not isinstance(raw, dict):
            return raw

        lowered = {str(k).lower(): v for k, v in raw.items()}

        language = lowered.get("language", lowered.get("lang", "mixed"))
        intent = lowered.get("intent", lowered.get("category", "other"))
        urgency = lowered.get("urgency", lowered.get("priority", "medium"))
        action = lowered.get(
            "recommended_action",
            lowered.get("action", lowered.get("next_action", "request_more_info")),
        )
        confidence = lowered.get("confidence", lowered.get("score", 0.55))
        uncertainty = lowered.get("uncertainty_reason", lowered.get("uncertainty", None))
        requires_human = lowered.get("requires_human", lowered.get("human_review", False))
        reply_en = lowered.get("customer_reply_en", lowered.get("reply_en", lowered.get("response_en", "")))
        reply_ar = lowered.get("customer_reply_ar", lowered.get("reply_ar", lowered.get("response_ar", "")))
        reasoning = lowered.get("reasoning", lowered.get("rationale", "Based on the provided message and policies."))
        evidence = lowered.get("evidence", lowered.get("citations", []))

        intent_map = {
            "refund": Intent.return_refund.value,
            "return": Intent.return_refund.value,
            "returns": Intent.return_refund.value,
            "order_tracking": Intent.order_status.value,
            "delivery": Intent.order_status.value,
            "payment": Intent.payment_issue.value,
            "medical": Intent.medical_safety.value,
            "safety": Intent.medical_safety.value,
            "unknown": Intent.other.value,
        }
        urgency_map = {"urgent": Urgency.high.value, "very_high": Urgency.critical.value}
        action_map = {
            "refund_request": Action.refund.value,
            "replacement": Action.exchange.value,
            "credit": Action.store_credit.value,
            "human_review": Action.escalate.value,
            "ask_more_info": Action.request_more_info.value,
            "none": Action.no_action.value,
        }

        normalized_intent = self._normalize_enum(intent, intent_map, Intent.other.value)
        if normalized_intent == Intent.other.value and isinstance(intent, str) and intent in [i.value for i in Intent]:
            normalized_intent = intent
        normalized_urgency = self._normalize_enum(urgency, urgency_map, Urgency.medium.value)
        if isinstance(urgency, str) and urgency in [u.value for u in Urgency]:
            normalized_urgency = urgency
        normalized_action = self._normalize_enum(action, action_map, Action.request_more_info.value)
        if isinstance(action, str) and action in [a.value for a in Action]:
            normalized_action = action

        try:
            confidence_f = float(confidence)
        except Exception:
            confidence_f = 0.55
        confidence_f = max(0.0, min(1.0, confidence_f))

        if isinstance(evidence, list):
            ev = []
            for item in evidence[:3]:
                if isinstance(item, dict):
                    pid = str(item.get("policy_id", item.get("id", "policy_1")))
                    quote = str(item.get("quote", item.get("text", ""))).strip()
                    if quote:
                        ev.append({"policy_id": pid, "quote": quote[:220]})
            evidence = ev
        else:
            evidence = []
        if not evidence:
            evidence = [{"policy_id": "policy_1", "quote": "No explicit citation returned by model; normalized fallback."}]

        if not isinstance(reply_en, str) or len(reply_en.strip()) < 20:
            reply_en = "Thank you for contacting Mumzworld support. We reviewed your request and will proceed based on policy. We may ask one additional detail to resolve this quickly."
        if not isinstance(reply_ar, str) or len(reply_ar.strip()) < 20:
            reply_ar = "شكرا لتواصلك مع دعم ممز ورلد. راجعنا طلبك وسنتابع وفق السياسة المعتمدة، وقد نطلب تفصيلا إضافيا واحدا لإتمام الحل بسرعة."

        if not isinstance(reasoning, str) or len(reasoning.strip()) < 12:
            reasoning = "Decision based on customer message, confidence, and retrieved policy evidence."

        if not isinstance(language, str) or language not in {"en", "ar", "mixed"}:
            has_ar = any("\u0600" <= ch <= "\u06FF" for ch in email_text)
            has_en = any(("a" <= ch.lower() <= "z") for ch in email_text)
            language = "mixed" if has_ar and has_en else ("ar" if has_ar else "en")

        if confidence_f < 0.6 and not uncertainty:
            uncertainty = "Low confidence due to incomplete or ambiguous customer details."

        # Heuristic guardrails: if model is generic/misaligned, recover intent from customer text.
        p = email_text.lower()
        if normalized_intent == Intent.other.value:
            if "return" in p or "refund" in p or "ارجاع" in p or "استرداد" in p:
                normalized_intent = Intent.return_refund.value
                normalized_action = Action.refund.value
                confidence_f = min(max(confidence_f, 0.72), 0.9)
            elif "exchange" in p or "replacement" in p or "استبدال" in p:
                normalized_intent = Intent.exchange.value
                normalized_action = Action.exchange.value
                confidence_f = min(max(confidence_f, 0.72), 0.9)
            elif "cancel" in p or "الغاء" in p:
                normalized_intent = Intent.cancellation.value
                normalized_action = Action.request_more_info.value
                confidence_f = min(max(confidence_f, 0.65), 0.85)
            elif "tracking" in p or "where is my order" in p:
                normalized_intent = Intent.order_status.value
                normalized_action = Action.request_more_info.value
                normalized_urgency = Urgency.high.value
                confidence_f = min(max(confidence_f, 0.68), 0.88)
            elif "charged twice" in p or "double charge" in p or "charged" in p:
                normalized_intent = Intent.payment_issue.value
                normalized_action = Action.escalate.value
                requires_human = True
                confidence_f = min(max(confidence_f, 0.78), 0.92)
            elif (
                "baby has fever" in p
                or "rash" in p
                or "doctor" in p
                or "لا يتنفس" in p
                or "طفلي" in p
                or "حمى" in p
            ):
                normalized_intent = Intent.medical_safety.value
                normalized_action = Action.escalate.value
                normalized_urgency = Urgency.critical.value
                requires_human = True
                confidence_f = min(max(confidence_f, 0.85), 0.97)

        return {
            "language": language,
            "intent": normalized_intent,
            "urgency": normalized_urgency,
            "recommended_action": normalized_action,
            "confidence": confidence_f,
            "uncertainty_reason": uncertainty,
            "requires_human": bool(requires_human),
            "customer_reply_en": reply_en.strip(),
            "customer_reply_ar": reply_ar.strip(),
            "reasoning": reasoning.strip(),
            "evidence": evidence,
        }

    def triage(self, email_text: str, order_context: dict | None) -> TriageOutput:
        prompt = self._build_prompt(email_text=email_text, order_context=order_context)
        raw = None
        model_error = None
        if self.real_client.enabled:
            try:
                raw = self.real_client.infer(prompt)
            except Exception as e:  # network, quota, gateway, or schema-adjacent failures
                model_error = str(e).splitlines()[0]
        if raw is None:
            raw = self.mock_client.infer(prompt)
        raw = self._normalize_response(raw, email_text=email_text)
        try:
            validated = TriageOutput.model_validate(raw)
            if model_error and validated.uncertainty_reason is None:
                validated.uncertainty_reason = f"Primary model unavailable; fallback used. Error: {model_error}"
            return validated
        except ValidationError as e:
            fallback = self.mock_client.infer(prompt)
            validated = TriageOutput.model_validate(fallback)
            validated.uncertainty_reason = (
                f"Model output failed schema validation; fallback used. Error: {str(e).splitlines()[0]}"
            )
            return validated
