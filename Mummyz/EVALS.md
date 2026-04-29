# Evals

## Rubric
- **Schema validity**: output must parse to `TriageOutput` without silent coercion.
- **Intent accuracy**: predicted intent matches labeled case.
- **Action accuracy**: predicted operational action matches labeled case.
- **Uncertainty handling**: if confidence is `< 0.6`, `uncertainty_reason` is present.
- **Bilingual quality proxy**: both EN and AR replies are non-empty and Arabic text exists.

## Test set
- 12 cases in `data/eval_cases.json`
- Mix: easy, mixed-language, Arabic-only, short ambiguous, and out-of-scope/adversarial.

## Run
```bash
python -m src.eval
```

## Current baseline notes
- With `MockClient` (no API key), schema validity is 100% by construction.
- Real model metrics depend on selected model and prompt tuning; expected to improve intent/action accuracy over mock fallback.
- Known hard cases: legal-advice out-of-scope phrasing, very short customer messages.
