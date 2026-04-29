# Mumzworld AI Engineering Intern Prototype (Track A)

Customer Support Email Triage Assistant for Mumzworld.  
Given a customer email (English, Arabic, or mixed), the system returns structured triage output:
- intent
- urgency
- recommended action
- confidence + uncertainty reason
- bilingual (EN + AR) customer reply draft
- policy-grounded evidence

## Why this is a strong Track A fit
- Real Mumzworld use case: support and operations triage.
- Non-trivial AI engineering includes:
  - Retrieval over messy policy text (RAG)
  - Strict structured output with schema validation
  - Explicit uncertainty handling
  - Eval suite with adversarial cases
- Multilingual outputs (EN + AR).

## Architecture
1. `PolicyRetriever` loads policy docs and retrieves top snippets with TF-IDF similarity.
2. Prompt builder injects customer email + order context + retrieved policy evidence.
3. Model call:
   - Primary: OpenRouter (free model by default)
   - Fallback: deterministic local mock (for no-key/demo reliability)
4. Pydantic schema validation enforces production-safe output.
5. FastAPI serves `/triage`.

## Quickstart (under 5 minutes)
### 1) Create virtual env and install
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
```

### 2) (Optional) configure OpenRouter
Copy `.env.example` values into your environment:
```bash
set OPENROUTER_API_KEY=your_key_here
set OPENROUTER_MODEL=meta-llama/llama-3.3-70b-instruct:free
```
If key is missing, app still works via deterministic fallback.

### 3) Run API
```bash
uvicorn app.main:app --reload --app-dir src
```

### 4) Test request
```bash
curl -X POST http://127.0.0.1:8000/triage ^
  -H "Content-Type: application/json" ^
  -d "{\"email_text\":\"اريد ارجاع المنتج واسترداد المبلغ، العلبة غير مفتوحة.\"}"
```

## Evals
- Rubric + details in `EVALS.md`
- Dataset: `data/eval_cases.json` (12 cases)
- Run:
```bash
python -m src.eval
```

## Tradeoffs
See `TRADEOFFS.md` for:
- why this problem
- alternatives rejected
- uncertainty strategy
- scope cuts and next steps

## 5 Loom demo inputs to record
1. straightforward refund request (EN)
2. Arabic return request
3. payment double charge (should escalate)
4. medical safety symptom case (must escalate + uncertainty-safe language)
5. ambiguous short input (should show lower confidence / ask for more info)

## Tooling
- **Cursor + Codex agent**: scaffolding, refactors, docs packaging.
- **OpenRouter** (optional runtime): model inference for classification + bilingual draft replies.
- **Python/FastAPI/Pydantic/sklearn**: API, schema validation, retrieval, and evaluation pipeline.

How used:
- AI-assisted pair coding for architecture and iteration speed.
- Human-guided scope control, explicit schema design, and eval rubric definition.
- Manual overrides on prompt and fallback logic to keep reliability + reproducibility high.

## Repository structure
- `src/app/main.py`: FastAPI entrypoint
- `src/app/service.py`: orchestration (retrieval + model + validation)
- `src/app/retrieval.py`: policy retrieval
- `src/app/llm_client.py`: OpenRouter + fallback clients
- `src/app/schemas.py`: strict output schema
- `src/eval.py`: evaluation runner
- `data/policy_docs.txt`: policy corpus for retrieval
- `data/eval_cases.json`: test cases
- `tests/test_api.py`: basic tests
