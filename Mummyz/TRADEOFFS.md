# Tradeoffs

## Why this problem
I picked **customer service email triage** because it is high-leverage for Mumzworld operations: high ticket volume, multilingual support, and measurable business outcomes (SLA, first-response quality, escalation precision).

## What I rejected
- **Pure chatbot**: faster demo, but weaker operational value and harder offline evaluation.
- **Recommendation generator**: useful, but harder to prove correctness quickly without richer product data.
- **Vision-heavy PDP generation**: attractive but requires robust image pipelines and stronger brand-copy QA than a 5-hour scope.

## Model and architecture decisions
- **RAG** over policy snippets using TF-IDF for deterministic, lightweight retrieval in a small prototype.
- **Structured output with Pydantic** to prevent malformed/partial outputs.
- **OpenRouter primary + deterministic fallback** for reliability without paid keys.

## Uncertainty handling
- Confidence score required in schema.
- `uncertainty_reason` required whenever confidence is low.
- Medical/safety language explicitly routes to human escalation.

## Scope cuts
- No persistent database of historical tickets.
- No full Arabic linguistic quality judge; used a light proxy in evals.
- No multi-step tool-calling agent loop beyond retrieval + generation.

## What next
- Add historical ticket retrieval and few-shot examples.
- Introduce calibration evals for confidence reliability.
- Build lightweight front-end inbox with reviewer feedback loop and active-learning retraining.
