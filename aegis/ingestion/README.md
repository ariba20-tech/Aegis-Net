# Module: Multimodal Intelligence & Data Ingestion
**Owner:** Sanjoli Vaibhav  
**Target:** Biomedical VLMs, Clinical NLP, Time-Series Analysis & FHIR Normalization

---

## 🎯 Purpose & Responsibilities
This module is responsible for ingesting multimodal patient data and extracting structured clinical observations:
1. **Medical Imaging (DICOM):** Preprocessing chest X-rays, CT scans, and applying Biomedical Vision-Language Models (e.g., Med-PaLM M, BioViL, or LLaVA-Med).
2. **Clinical EHR Notes & Labs:** Processing unstructured clinician notes, discharge summaries, and lab panels with Clinical NLP (e.g., ClinicalBERT, GatorTron, BioClinicalBERT).
3. **Continuous Vitals:** Analyzing time-series signals (ECG waveforms, SpO₂ desaturations, blood pressure trends, heart rate variability).
4. **Unit Normalization & FHIR:** Converting raw incoming data into standardized units and FHIR observation formats.

---

## 🔌 Integration Contract with Ariba's Orchestrator
Every specialized agent developed in this module must return an `AgentFindingReport` containing one or more `ClinicalFinding` objects defined in `aegis.contracts.findings`.

### Expected Output Example:
```python
from aegis.contracts.findings import AgentFindingReport, ClinicalFinding, ModalityType, SeverityLevel

report = AgentFindingReport(
    agent_name="VisionAgent",
    modality=ModalityType.VISION,
    overall_confidence=0.92,
    findings=[
        ClinicalFinding(
            finding_id="F-VIS-001",
            modality=ModalityType.VISION,
            concept_name="Right Lower Lobe Consolidation",
            observation="Patchy opacity in the right lower lobe suggestive of bacterial pneumonia.",
            evidence_or_roi="bbox:[140, 210, 310, 420]",
            confidence=0.92,
            severity=SeverityLevel.MODERATE,
            metadata={"dicom_modality": "DX", "slice": "PA View"}
        )
    ],
    raw_summary="Probable right lower lobe pneumonia with no pneumothorax."
)
```

---

## 📂 File Architecture
- `dicom_processor.py`: Ingestion, windowing, CLAHE contrast enhancement, and standardization of DICOM / medical images.
- `vision_agent.py`: Zonal radiomics & Biomedical VLM inference for chest radiographs and medical images.
- `ehr_agent.py`: Negation-aware Clinical NLP pipeline for extracting symptoms, cardiopulmonary diagnoses, and normalized lab values.
- `vitals_agent.py`: Time-series anomaly detection, trend slope analysis, Shock Index/MAP, and PhysioNet/MIMIC-IV-ED telemetry processing.
- `fhir_normalizer.py`: Units normalization (e.g. °F→°C, mg/dL vs mmol/L, SpO₂) and FHIR R4 `Observation` alignment with LOINC/UCUM codes.
- `dataset_loader.py`: Real-dataset adapters for MTSamples (`data/raw/mtsamples.csv`), MIMIC-IV-ED (`data/raw/mimic_demo/`), PhysioNet `.psv` telemetry, and LangGraph `EncounterState` conversion.

## 🧪 Running on Real Datasets (MTSamples)
Place `mtsamples.csv` in `data/raw/mtsamples.csv` and run:
```bash
python -m aegis.ingestion.dataset_loader
```

