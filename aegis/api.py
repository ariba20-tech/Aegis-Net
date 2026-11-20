"""
AEGIS-NET Central REST API Server
Built for Padmini's Frontend & External Clinical System Integration.
Maintained by: Ariba Hurrain Hussain (Orchestration & Integration)
"""

import time
import os
import json
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Imports from Aegis Core
from aegis.orchestrator.graph import get_compiled_orchestrator
from aegis.contracts.state import EncounterState
from aegis.contracts.findings import ModalityType, SeverityLevel, ClinicalFinding
from aegis.contracts.evaluation import TriageLevel, DoctorCriticVerdict, FinalClinicalReport
from aegis.orchestrator.metrics import global_metrics_tracker

app = FastAPI(
    title="AEGIS-NET Clinical AI API",
    description="Central Multimodal Multi-Agent Orchestration Backend powered by LangGraph.",
    version="1.0.0"
)

# Enable CORS so Padmini's frontend (React, Vue, Streamlit, HTML) can call without domain restrictions
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global compiled orchestrator singleton
orchestrator = get_compiled_orchestrator()

# Helper to load sample cases
DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sample_encounters.json")


def load_cases() -> List[Dict[str, Any]]:
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH, "r") as f:
            return json.load(f)
    return []


# Request / Response Schemas
class AssessmentRequest(BaseModel):
    patient_id: str = Field(..., json_schema_extra={"example": "PT-RESP-1001"})
    encounter_id: Optional[str] = Field(default="ENC-ED-AUTO")
    max_retries: Optional[int] = Field(default=2, ge=0, le=5)
    raw_inputs: Optional[Dict[str, Any]] = None  # If None, looks up from benchmark queue


class AssessmentResponse(BaseModel):
    patient_id: str
    encounter_id: str
    triage_level: str
    total_iterations: int
    latency_ms: float
    confidence_gain: float
    synthesized_diagnosis: List[str]
    critical_findings: List[Dict[str, Any]]
    recommended_actions: List[str]
    critic_verdict: Dict[str, Any]
    fhir_bundle: Dict[str, Any]
    audit_trace_id: str
    audit_trail: List[Dict[str, Any]]


@app.get("/")
def root():
    return {
        "system": "AEGIS-NET",
        "description": "Multimodal Multi-Agent Clinical AI Backend",
        "orchestrator_owner": "Ariba Hurrain Hussain",
        "interactive_docs": "/docs",
        "status": "ready"
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "langgraph_orchestrator": "compiled_and_active",
        "total_assessments_logged": len(global_metrics_tracker.records)
    }


@app.get("/api/queue")
def get_patient_queue():
    """Returns the list of patients in the emergency triage queue."""
    cases = load_cases()
    return [
        {
            "patient_id": c["patient_id"],
            "encounter_id": c["encounter_id"],
            "age": c["demographics"]["age"],
            "gender": c["demographics"]["gender"],
            "chief_complaint": c["demographics"]["chief_complaint"],
            "expected_triage": c["expected_triage"],
            "scenario": c["clinical_scenario"]
        }
        for c in cases
    ]


@app.get("/api/queue/{patient_id}")
def get_patient_details(patient_id: str):
    cases = load_cases()
    for c in cases:
        if c["patient_id"].lower() == patient_id.lower():
            return c
    raise HTTPException(status_code=404, detail=f"Patient '{patient_id}' not found in queue.")


@app.post("/api/assess", response_model=AssessmentResponse)
def assess_encounter(req: AssessmentRequest):
    """
    Executes the full cyclic LangGraph multi-agent orchestration:
    1. Ingestion & Agents (Sanjoli)
    2. Cross-Agent Debate & Doctor-Critic (Padmini)
    3. Cyclic Retry Routing if low-confidence (Ariba)
    4. Triage & FHIR Output
    """
    start_time = time.time()
    cases = load_cases()

    # Resolve raw inputs: from payload or matching patient_id
    raw_inputs = req.raw_inputs
    if not raw_inputs:
        matched = next((c for c in cases if c["patient_id"].lower() == req.patient_id.lower()), None)
        if not matched:
            raise HTTPException(status_code=404, detail=f"No clinical inputs provided and patient '{req.patient_id}' not found in benchmark.")
        raw_inputs = matched["raw_inputs"]

    # Initial state
    state: EncounterState = {
        "patient_id": req.patient_id,
        "encounter_id": req.encounter_id or f"ENC-{int(time.time())}",
        "iteration": 1,
        "max_retries": req.max_retries or 2,
        "raw_inputs": raw_inputs,
        "encounter_context": {},
        "agent_reports": [],
        "accumulated_findings": [],
        "conflicts": [],
        "critic_verdict": None,
        "retry_targets": [],
        "retry_prompt": None,
        "triage_level": None,
        "final_report": None,
        "audit_trail": []
    }

    # Execute LangGraph cyclic engine
    output = orchestrator.invoke(state)
    elapsed_ms = (time.time() - start_time) * 1000

    report: Optional[FinalClinicalReport] = output.get("final_report")
    critic: Optional[DoctorCriticVerdict] = output.get("critic_verdict")

    if not report or not critic:
        raise HTTPException(status_code=500, detail="Orchestrator failed to produce final clinical report.")

    # Record metrics
    init_conf = 0.85
    final_conf = critic.verification_confidence
    metric_record = global_metrics_tracker.record_run(
        patient_id=req.patient_id,
        encounter_id=req.encounter_id,
        iterations=output.get("iteration", 1),
        initial_confidence=init_conf,
        final_confidence=final_conf,
        conflicts_count=len(output.get("conflicts", [])),
        triage=report.triage.value,
        latency_ms=elapsed_ms,
        critic_notes=critic.critique_notes
    )

    return AssessmentResponse(
        patient_id=report.patient_id,
        encounter_id=report.encounter_id,
        triage_level=report.triage.value,
        total_iterations=output.get("iteration", 1),
        latency_ms=elapsed_ms,
        confidence_gain=metric_record.confidence_gain,
        synthesized_diagnosis=report.synthesized_diagnosis,
        critical_findings=[f.model_dump() for f in report.critical_findings],
        recommended_actions=report.recommended_actions,
        critic_verdict=critic.model_dump(),
        fhir_bundle=report.fhir_bundle,
        audit_trace_id=report.audit_trace_id,
        audit_trail=output.get("audit_trail", [])
    )


@app.get("/api/metrics")
def get_performance_metrics():
    """Returns aggregated performance statistics for research paper and presentation."""
    return global_metrics_tracker.get_summary_statistics()


@app.get("/api/fhir/{patient_id}")
def get_fhir_bundle(patient_id: str):
    """Retrieves generated FHIR DiagnosticReport bundle for an assessed patient."""
    cases = load_cases()
    matched = next((c for c in cases if c["patient_id"].lower() == patient_id.lower()), None)
    if not matched:
        raise HTTPException(status_code=404, detail="Patient not found.")

    res = assess_encounter(AssessmentRequest(patient_id=patient_id))
    return res.fhir_bundle
