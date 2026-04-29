from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, conlist


class Intent(str, Enum):
    order_status = "order_status"
    return_refund = "return_refund"
    exchange = "exchange"
    cancellation = "cancellation"
    payment_issue = "payment_issue"
    product_question = "product_question"
    medical_safety = "medical_safety"
    other = "other"


class Urgency(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


class Action(str, Enum):
    refund = "refund"
    exchange = "exchange"
    store_credit = "store_credit"
    escalate = "escalate"
    request_more_info = "request_more_info"
    no_action = "no_action"


class Evidence(BaseModel):
    policy_id: str = Field(..., description="Policy snippet identifier")
    quote: str = Field(..., min_length=4, max_length=220)


class TriageOutput(BaseModel):
    language: Literal["en", "ar", "mixed"]
    intent: Intent
    urgency: Urgency
    recommended_action: Action
    confidence: float = Field(..., ge=0.0, le=1.0)
    uncertainty_reason: str | None = Field(
        default=None, description="Required when confidence is below 0.6"
    )
    requires_human: bool
    customer_reply_en: str = Field(..., min_length=20, max_length=700)
    customer_reply_ar: str = Field(..., min_length=20, max_length=700)
    reasoning: str = Field(..., min_length=12, max_length=500)
    evidence: conlist(Evidence, min_length=1, max_length=3)


class TriageRequest(BaseModel):
    email_text: str = Field(..., min_length=8, max_length=3000)
    order_context: dict | None = None
