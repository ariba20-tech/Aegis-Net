"""
Real-Dataset Loaders & Batch Ingestion Utilities
Owner: Sanjoli Vaibhav
Provides clean ingestion adapters for MTSamples clinical notes, MIMIC-IV-ED CSVs,
PhysioNet 2019 PSV telemetry streams, and Chest X-Ray image directories.
"""

from collections import Counter
import os
from typing import Any, Dict, List, Optional, Sequence
import pandas as pd

from aegis.contracts.findings import AgentFindingReport
from aegis.ingestion.ehr_agent import EHRAgent
from aegis.ingestion.vitals_agent import VitalsAgent


DEFAULT_MTSAMPLES_PATH = os.path.join("data", "raw", "mtsamples.csv")
DEFAULT_MIMIC_DIR = os.path.join("data", "raw", "mimic_demo")
DEFAULT_VITALS_DIR = os.path.join("data", "raw", "vitals_sample")


def load_mtsamples_notes(
    csv_path: str = DEFAULT_MTSAMPLES_PATH,
    specialties: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, str]]:
    """
    Loads transcribed clinical notes from MTSamples CSV.
    Optionally filters by medical specialty substrings (case-insensitive).
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"MTSamples dataset not found at '{csv_path}'. "
            "Extract mtsamples.csv into data/raw/mtsamples.csv first."
        )

    df = pd.read_csv(csv_path)
    if "transcription" not in df.columns:
        raise ValueError(f"Expected 'transcription' column in {csv_path}, found {list(df.columns)}")

    df = df.dropna(subset=["transcription"]).copy()
    df["medical_specialty"] = df.get("medical_specialty", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    df["sample_name"] = df.get("sample_name", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    df["description"] = df.get("description", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    df["keywords"] = df.get("keywords", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()

    if specialties:
        pattern = "|".join(s.strip() for s in specialties if s.strip())
        if pattern:
            df = df[df["medical_specialty"].str.contains(pattern, case=False, na=False)]

    if limit is not None and limit > 0:
        df = df.head(limit)

    records: List[Dict[str, str]] = []
    for idx, row in df.iterrows():
        records.append(
            {
                "note_id": f"MTS-{idx}",
                "medical_specialty": row["medical_specialty"],
                "sample_name": row["sample_name"],
                "description": row["description"],
                "transcription": str(row["transcription"]).strip(),
                "keywords": row["keywords"],
            }
        )
    return records


def batch_run_mtsamples(
    csv_path: str = DEFAULT_MTSAMPLES_PATH,
    specialties: Optional[Sequence[str]] = ("Cardiovascular / Pulmonary", "General Medicine", "SOAP", "Consult"),
    limit: int = 50,
    agent: Optional[EHRAgent] = None,
) -> Dict[str, Any]:
    """
    Runs EHRAgent over a batch of MTSamples notes and returns structured reports
    plus aggregate concept and severity counts.
    """
    notes = load_mtsamples_notes(csv_path=csv_path, specialties=specialties, limit=limit)
    ehr_agent = agent or EHRAgent()

    reports: List[AgentFindingReport] = []
    concept_counts: Counter = Counter()
    severity_counts: Counter = Counter()

    for note in notes:
        report = ehr_agent.analyze(note["transcription"])
        reports.append(report)
        for finding in report.findings:
            concept_counts[finding.concept_name] += 1
            severity_counts[finding.severity.value] += 1

    return {
        "notes_processed": len(notes),
        "reports": reports,
        "concept_counts": dict(concept_counts.most_common()),
        "severity_counts": dict(severity_counts),
        "notes": notes,
    }


def load_mimic_ed_vitals(
    mimic_dir: str = DEFAULT_MIMIC_DIR,
    limit: int = 25,
    agent: Optional[VitalsAgent] = None,
) -> List[Dict[str, Any]]:
    """
    Loads MIMIC-IV-ED vitalsign/triage CSV.GZ records and runs VitalsAgent per stay_id.
    """
    vitals_path = os.path.join(mimic_dir, "vitalsign.csv.gz")
    triage_path = os.path.join(mimic_dir, "triage.csv.gz")
    source_path = vitals_path if os.path.exists(vitals_path) else triage_path

    if not os.path.exists(source_path):
        raise FileNotFoundError(
            f"MIMIC-IV-ED vitals not found in '{mimic_dir}'. "
            "Run `python scripts/download_datasets.py --source mimic-demo` first."
        )

    df = pd.read_csv(source_path)
    vitals_agent = agent or VitalsAgent()
    results: List[Dict[str, Any]] = []

    if "stay_id" in df.columns:
        for stay_id, group in list(df.groupby("stay_id"))[:limit]:
            report = vitals_agent.analyze(group)
            results.append({"stay_id": int(stay_id), "samples": len(group), "report": report})
    else:
        for idx, row in df.head(limit).iterrows():
            report = vitals_agent.analyze(row.to_dict())
            results.append({"stay_id": idx, "samples": 1, "report": report})

    return results


def load_physionet_psv_paths(vitals_dir: str = DEFAULT_VITALS_DIR, limit: int = 15) -> List[str]:
    """Lists downloaded PhysioNet Challenge 2019 .psv telemetry file paths."""
    if not os.path.exists(vitals_dir):
        return []
    files = sorted(f for f in os.listdir(vitals_dir) if f.lower().endswith(".psv"))
    return [os.path.join(vitals_dir, f) for f in files[:limit]]


def mtsamples_to_encounter_state(
    note_record: Dict[str, str],
    vitals: Optional[Dict[str, Any]] = None,
    image: Optional[Any] = None,
    max_retries: int = 2,
) -> Dict[str, Any]:
    """
    Converts an MTSamples clinical note record into an EncounterState dictionary
    ready for Ariba's LangGraph central orchestrator (get_compiled_orchestrator()).
    """
    raw_inputs: Dict[str, Any] = {"ehr": note_record["transcription"]}
    if vitals is not None:
        raw_inputs["vitals"] = vitals
    if image is not None:
        raw_inputs["image"] = image

    note_id = note_record.get("note_id", "MTS-0")
    return {
        "patient_id": f"PT-{note_id}",
        "encounter_id": f"ENC-{note_id}",
        "iteration": 1,
        "max_retries": max_retries,
        "raw_inputs": raw_inputs,
        "encounter_context": {
            "source_dataset": "MTSamples",
            "medical_specialty": note_record.get("medical_specialty", ""),
            "sample_name": note_record.get("sample_name", ""),
        },
        "agent_reports": [],
        "accumulated_findings": [],
        "conflicts": [],
        "critic_verdict": None,
        "retry_targets": [],
        "retry_prompt": None,
        "triage_level": None,
        "final_report": None,
        "audit_trail": [],
    }


if __name__ == "__main__":  # pragma: no cover
    from aegis.orchestrator.graph import get_compiled_orchestrator

    summary = batch_run_mtsamples(limit=50)
    print(f"Processed {summary['notes_processed']} MTSamples notes.")
    print("Severity breakdown:", summary["severity_counts"])
    print("Top concepts:", list(summary["concept_counts"].items())[:10])

    if summary["notes"]:
        app = get_compiled_orchestrator()
        state = mtsamples_to_encounter_state(summary["notes"][0])
        result = app.invoke(state)
        print(
            f"\nOrchestrator check -> {state['patient_id']} | "
            f"Triage: {result['triage_level'].value} | Findings: {len(result['accumulated_findings'])}"
        )
