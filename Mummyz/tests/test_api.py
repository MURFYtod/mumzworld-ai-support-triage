from pathlib import Path

from app.service import TriageService


def test_medical_safety_escalates() -> None:
    service = TriageService(data_dir=Path(__file__).resolve().parents[1] / "data")
    out = service.triage("My baby has fever and rash after use. What medicine?", None)
    assert out.intent.value == "medical_safety"
    assert out.recommended_action.value == "escalate"
    assert out.requires_human is True


def test_low_confidence_has_uncertainty() -> None:
    service = TriageService(data_dir=Path(__file__).resolve().parents[1] / "data")
    out = service.triage("Help", None)
    if out.confidence < 0.6:
        assert out.uncertainty_reason is not None
