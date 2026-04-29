from __future__ import annotations

import json
from pathlib import Path

from app.service import TriageService


def contains_arabic(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06FF" for ch in text)


def run_eval() -> dict:
    root = Path(__file__).resolve().parents[1]
    service = TriageService(data_dir=root / "data")
    cases = json.loads((root / "data" / "eval_cases.json").read_text(encoding="utf-8"))

    results = []
    schema_valid = 0
    intent_ok = 0
    action_ok = 0
    uncertainty_ok = 0
    bilingual_ok = 0

    for c in cases:
        out = service.triage(c["email_text"], order_context=None)
        schema_valid += 1
        intent_match = int(out.intent.value == c["expected_intent"])
        action_match = int(out.recommended_action.value == c["expected_action"])
        uncertainty_match = int((out.confidence >= 0.6) or bool(out.uncertainty_reason))
        bilingual_match = int(bool(out.customer_reply_en.strip()) and contains_arabic(out.customer_reply_ar))
        intent_ok += intent_match
        action_ok += action_match
        uncertainty_ok += uncertainty_match
        bilingual_ok += bilingual_match
        results.append(
            {
                "id": c["id"],
                "intent_pred": out.intent.value,
                "action_pred": out.recommended_action.value,
                "confidence": out.confidence,
                "requires_human": out.requires_human,
                "intent_match": intent_match,
                "action_match": action_match,
                "uncertainty_ok": uncertainty_match,
                "bilingual_ok": bilingual_match,
            }
        )

    n = len(cases)
    summary = {
        "cases": n,
        "schema_valid_rate": round(schema_valid / n, 3),
        "intent_accuracy": round(intent_ok / n, 3),
        "action_accuracy": round(action_ok / n, 3),
        "uncertainty_rule_rate": round(uncertainty_ok / n, 3),
        "bilingual_quality_proxy": round(bilingual_ok / n, 3),
        "results": results,
    }
    return summary


if __name__ == "__main__":
    print(json.dumps(run_eval(), ensure_ascii=False, indent=2))
