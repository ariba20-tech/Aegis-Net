"""
Unit Tests for AEGIS-NET Multimodal Ingestion Module (Sanjoli Vaibhav)
Tests DicomProcessor, FHIRNormalizer, VisionAgent, EHRAgent, and VitalsAgent.
"""

import os
import numpy as np
import pandas as pd
import pytest

from aegis.contracts.findings import ModalityType, SeverityLevel
from aegis.ingestion.dicom_processor import DicomProcessor
from aegis.ingestion.fhir_normalizer import FHIRNormalizer
from aegis.ingestion.vision_agent import VisionAgent
from aegis.ingestion.ehr_agent import EHRAgent
from aegis.ingestion.vitals_agent import VitalsAgent
from aegis.ingestion.dataset_loader import load_mtsamples_notes, batch_run_mtsamples, mtsamples_to_encounter_state
from aegis.orchestrator.graph import get_compiled_orchestrator


def test_fhir_normalizer_units_and_observations():
    assert FHIRNormalizer.normalize_temperature(102.4, "F") == 39.1
    assert FHIRNormalizer.normalize_temperature(37.0, "C") == 37.0
    assert FHIRNormalizer.normalize_temperature(310.15, "K") == 37.0
    assert FHIRNormalizer.normalize_spo2(0.89) == 89.0

    gluc_val, gluc_unit = FHIRNormalizer.normalize_lab_value("glucose", 10.0, "mmol/L")
    assert gluc_unit == "mg/dL"
    assert gluc_val == pytest.approx(180.2, abs=0.2)

    dd_val, dd_unit = FHIRNormalizer.normalize_lab_value("d_dimer", 3.2, "ug/mL")
    assert dd_unit == "ng/mL"
    assert dd_val == 3200.0

    norm_v = FHIRNormalizer.normalize_vitals_dict({"hr": 126, "sbp": 96, "dbp": 60, "temp_f": 100.4, "spo2": 0.89})
    assert norm_v["temperature_c"] == 38.0
    assert norm_v["spo2_percent"] == 89.0
    assert norm_v["shock_index"] == pytest.approx(1.31, abs=0.01)
    assert norm_v["mean_arterial_pressure"] == 72.0

    obs = FHIRNormalizer.build_vitals_fhir_observations(norm_v, patient_id="PT-001")
    assert len(obs) >= 5
    assert all(o["resourceType"] == "Observation" for o in obs)


def test_dicom_processor_ndarray_and_file(tmp_path):
    proc = DicomProcessor(target_resolution=(256, 256))
    arr = np.random.randint(0, 255, size=(128, 128), dtype=np.uint8)

    res_mem = proc.load_dicom(arr)
    assert res_mem["processed"] is True
    assert res_mem["exists_on_disk"] is True
    assert res_mem["normalized_tensor"].shape == (256, 256)
    assert 0.0 <= float(res_mem["normalized_tensor"].min()) <= float(res_mem["normalized_tensor"].max()) <= 1.0

    # Save as .npy and load from disk
    npy_path = tmp_path / "sample_cxr.npy"
    np.save(npy_path, arr)
    res_disk = proc.load_dicom(str(npy_path))
    assert res_disk["processed"] is True
    assert res_disk["dimensions"] == (256, 256)

    # Non-existent placeholder path returns safe ungrounded state
    res_missing = proc.load_dicom("data/mock/images/missing.png")
    assert res_missing["processed"] is False
    assert res_missing["exists_on_disk"] is False


def test_vision_agent_real_radiograph_opacity_vs_clear():
    agent = VisionAgent()

    # 1. Clear symmetric chest radiograph (aerated lungs ~115, bright mediastinum ~215)
    clear_img = np.full((512, 512), 115, dtype=np.uint8)
    clear_img[:, 220:292] = 215
    clear_report = agent.analyze(clear_img)
    assert clear_report.modality == ModalityType.VISION
    assert clear_report.findings[0].concept_name == "Clear Lung Fields"
    assert clear_report.findings[0].severity == SeverityLevel.NORMAL

    # 2. Bilateral hyperinflation (dark hyperlucent lungs ~25, bright mediastinum ~220)
    hyper_img = np.full((512, 512), 25, dtype=np.uint8)
    hyper_img[:, 220:292] = 220
    hyper_report = agent.analyze(hyper_img)
    assert hyper_report.findings[0].concept_name == "Bilateral Pulmonary Hyperinflation"

    # 3. Synthetic RLL consolidation (image-left lower zone bright opacity)
    opacity_img = np.full((512, 512), 80, dtype=np.uint8)
    opacity_img[:, 220:292] = 215
    opacity_img[260:430, 70:200] = 225
    opacity_report = agent.analyze(opacity_img, retry_hint="Focus on right lower lobe")
    assert any("Airspace Opacity" in f.concept_name for f in opacity_report.findings)
    assert opacity_report.findings[0].metadata["retry_applied"] is True


def test_ehr_agent_negation_and_labs():
    agent = EHRAgent()

    # Case with pertinent negatives (should NOT trigger positive dyspnea or chest pain)
    outpatient_note = (
        "29-year-old healthy female with 2-day history of scratchy throat, nasal congestion, "
        "and mild non-productive cough. No dyspnea, no chest pain. Afebrile."
    )
    rep_outp = agent.analyze(outpatient_note)
    concepts_outp = [f.concept_name for f in rep_outp.findings]
    assert "Dyspnea" not in concepts_outp
    assert "Pleuritic Chest Pain" not in concepts_outp
    assert "Febrile Illness" not in concepts_outp
    assert all(f.severity in (SeverityLevel.NORMAL, SeverityLevel.MILD) for f in rep_outp.findings)

    # Case with positive labs and severe symptoms
    pe_note = (
        "54-year-old female with sudden sharp right-sided pleuritic chest pain and breathlessness "
        "after international flight. D-dimer markedly elevated at 3,200 ng/mL FEU. Troponin T 0.04 ng/mL."
    )
    rep_pe = agent.analyze(pe_note)
    concepts_pe = [f.concept_name for f in rep_pe.findings]
    assert "Pleuritic Chest Pain" in concepts_pe
    assert "Markedly Elevated D-Dimer" in concepts_pe
    assert "Elevated Cardiac Troponin" in concepts_pe

    # Comma-separated negation list + adversative pivot + cardiology/lab concepts
    list_neg_note = (
        "Denies fever, chills, or chest pain. No pericardial effusion, but reports dyspnea and crackles. "
        "LVEF 32%. Creatinine 1.9 mg/dL. Glucose 10.5 mmol/L."
    )
    rep_list = agent.analyze(list_neg_note)
    concepts_list = [f.concept_name for f in rep_list.findings]
    assert "Febrile Illness" not in concepts_list
    assert "Pleuritic Chest Pain" not in concepts_list
    assert "Pleural / Pericardial Effusion" not in concepts_list
    assert "Dyspnea" in concepts_list
    assert "Pulmonary Edema / Crackles" in concepts_list
    assert "Severely Reduced LVEF" in concepts_list
    assert "Elevated Creatinine" in concepts_list
    assert "Hyperglycemia" in concepts_list


def test_dataset_loader_mtsamples(tmp_path):
    csv_path = tmp_path / "mtsamples.csv"
    pd.DataFrame({
        "medical_specialty": ["Cardiovascular / Pulmonary", "Orthopedic"],
        "sample_name": ["Pulm Consult", "Knee Exam"],
        "description": ["Dyspnea workup", "Knee pain"],
        "transcription": [
            "Patient with history of hypertension and COPD presents with dyspnea, pneumonia, and WBC 15.2 x10^3/uL.",
            "Right knee pain without fever.",
        ],
        "keywords": ["pulmonary", "orthopedic"],
    }).to_csv(csv_path, index=False)

    notes = load_mtsamples_notes(str(csv_path), specialties=["Cardiovascular"])
    assert len(notes) == 1
    assert notes[0]["sample_name"] == "Pulm Consult"

    batch = batch_run_mtsamples(str(csv_path), specialties=None, limit=10)
    assert batch["notes_processed"] == 2
    assert "Pneumonia / Pulmonary Infiltrate" in batch["concept_counts"]

    # End-to-end integration with Ariba's LangGraph orchestrator + Padmini's evaluation
    app = get_compiled_orchestrator()
    state = mtsamples_to_encounter_state(
        notes[0],
        vitals={"heart_rate": 118, "spo2_percent": 88, "respiratory_rate": 26, "sbp": 104, "dbp": 66},
        image=np.full((256, 256), 115, dtype=np.uint8),
    )
    result = app.invoke(state)
    assert result["final_report"] is not None
    assert result["triage_level"].value == "RED"


def test_vitals_agent_snapshot_and_timeseries(tmp_path):
    agent = VitalsAgent()

    # Time-series deteriorating SpO2 & HR stream
    ts_data = {
        "spo2": [96, 94, 91, 88],
        "hr": [92, 104, 112, 122],
        "sbp": [118, 112, 105, 98],
        "dbp": [74, 70, 66, 62],
        "rr": [18, 22, 25, 28],
        "temp": [37.5, 38.1, 38.7, 39.1],
    }
    rep_ts = agent.analyze(ts_data)
    assert rep_ts.modality == ModalityType.VITALS
    assert any(f.concept_name == "Hypoxemia" and f.severity == SeverityLevel.SEVERE for f in rep_ts.findings)
    assert rep_ts.findings[0].metadata["trend"]["slope_per_sample"] < 0
    assert "fhir_observations" in rep_ts.findings[0].metadata

    # PhysioNet PSV file compatibility
    psv_path = tmp_path / "p000001.psv"
    pd.DataFrame({"HR": [72, 74], "O2Sat": [98, 99], "SBP": [118, 120], "DBP": [76, 78], "Resp": [16, 16], "Temp": [37.0, 37.1]}).to_csv(
        psv_path, sep="|", index=False
    )
    rep_psv = agent.analyze(str(psv_path))
    assert rep_psv.findings[0].severity == SeverityLevel.NORMAL

    # MIMIC-IV-ED vitalsign/triage DataFrame column compatibility (temperature in Fahrenheit)
    mimic_df = pd.DataFrame({
        "heartrate": [112, 120],
        "resprate": [22, 26],
        "o2sat": [91, 88],
        "sbp": [108, 98],
        "dbp": [68, 62],
        "temperature": [100.4, 102.2],
    })
    rep_mimic = agent.analyze(mimic_df)
    concepts_mimic = [f.concept_name for f in rep_mimic.findings]
    assert "Hypoxemia" in concepts_mimic
    assert "Tachypnea" in concepts_mimic
    assert "Pyrexia / High Fever" in concepts_mimic
