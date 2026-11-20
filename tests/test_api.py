"""
Automated Integration Tests for AEGIS-NET REST API Server
Validates that Padmini's frontend or external services can invoke endpoints cleanly.
"""

from fastapi.testclient import TestClient
from aegis.api import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["system"] == "AEGIS-NET"


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_queue_endpoints():
    response = client.get("/api/queue")
    assert response.status_code == 200
    queue = response.json()
    assert len(queue) >= 1
    patient_id = queue[0]["patient_id"]

    # Test single patient detail
    single_res = client.get(f"/api/queue/{patient_id}")
    assert single_res.status_code == 200
    assert single_res.json()["patient_id"] == patient_id


def test_assess_endpoint():
    payload = {
        "patient_id": "PT-RESP-1001",
        "encounter_id": "ENC-TEST-API",
        "max_retries": 2
    }
    response = client.post("/api/assess", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["patient_id"] == "PT-RESP-1001"
    assert data["triage_level"] in ("RED", "YELLOW", "GREEN")
    assert len(data["synthesized_diagnosis"]) > 0
    assert "resourceType" in data["fhir_bundle"]


def test_metrics_endpoint():
    response = client.get("/api/metrics")
    assert response.status_code == 200
    assert "total_encounters_evaluated" in response.json()
