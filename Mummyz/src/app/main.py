from pathlib import Path

from fastapi import FastAPI

from app.schemas import TriageRequest, TriageOutput
from app.service import TriageService

app = FastAPI(title="Mumzworld AI Triage", version="0.1.0")
service = TriageService(data_dir=Path(__file__).resolve().parents[2] / "data")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/triage", response_model=TriageOutput)
def triage(payload: TriageRequest) -> TriageOutput:
    return service.triage(email_text=payload.email_text, order_context=payload.order_context)
