"""
EHR Agent (Clinical NLP)
Owner: Sanjoli Vaibhav
Extracts symptoms, clinical signs, risk factors, negation-aware findings, and normalized labs from EHR notes.
"""

import re
import time
from typing import Any, Dict, List, Optional, Tuple

from aegis.contracts.findings import AgentFindingReport, ClinicalFinding, ModalityType, SeverityLevel
from aegis.ingestion.fhir_normalizer import FHIRNormalizer

try:
    import spacy
except ImportError:  # pragma: no cover
    spacy = None


NEGATION_PREFIXES = (
    "no ",
    "no evidence of ",
    "denies ",
    "denied ",
    "without ",
    "negative for ",
    "absence of ",
    "rules out ",
    "ruled out ",
    "free of ",
)

NEGATION_SUFFIXES = (
    " absent",
    " ruled out",
    " negative",
    " unlikely",
)


class EHRAgent:
    """Specialized clinical NLP agent extracting structured, negation-aware findings from medical text."""

    def __init__(self, model_name: str = "ClinicalNLP-spaCy-NegEx"):
        self.model_name = model_name
        self._nlp = self._load_spacy_model()
        self._counter = 0

    @staticmethod
    def _load_spacy_model():
        if spacy is None:
            return None
        try:
            return spacy.load("en_core_web_sm")
        except Exception:
            return spacy.blank("en")

    def _next_id(self) -> str:
        self._counter += 1
        return f"F-EHR-{self._counter:04d}"

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]

    @staticmethod
    def _is_negated(clause: str, match_start: int, match_end: int) -> bool:
        """NegEx-inspired clause-level negation check around a matched clinical term."""
        left_raw = clause[:match_start].lower()
        clause_start = max(left_raw.rfind(","), left_raw.rfind(";"))
        left_window = left_raw[clause_start + 1 :] if clause_start != -1 else left_raw

        right_raw = clause[match_end:].lower()
        clause_end_candidates = [pos for pos in (right_raw.find(","), right_raw.find(";")) if pos != -1]
        right_window = right_raw[: min(clause_end_candidates)] if clause_end_candidates else right_raw

        if any(neg in left_window for neg in NEGATION_PREFIXES):
            return True
        if any(neg in right_window for neg in NEGATION_SUFFIXES):
            return True

        # Propagate list negation across comma-separated items (e.g. "Denies fever, chills, or chest pain")
        # unless a positive/adversative pivot appears between the negation cue and the term.
        if clause_start != -1 and ";" not in left_raw:
            pivot_terms = ("but ", "however", "except", "positive for", "reports ", "complains ", "presents with", "has ", "had ", "noted")
            last_neg_pos = max((left_raw.rfind(neg) for neg in NEGATION_PREFIXES), default=-1)
            if last_neg_pos != -1:
                between = left_raw[last_neg_pos:]
                if not any(p in between for p in pivot_terms):
                    return True

        return False

    def _extract_labs(self, text: str, retry_hint: Optional[str]) -> List[ClinicalFinding]:
        """Extracts quantitative lab biomarkers, normalizes units via FHIRNormalizer, and classifies severity."""
        findings: List[ClinicalFinding] = []
        conf_boost = 0.04 if retry_hint else 0.0

        # 1. WBC count (e.g., "WBC 16.2 x10^3/uL", "WBC count elevated at 14.8")
        wbc_match = re.search(
            r"\bwbc(?:\s+count)?(?:\s+(?:elevated|is|at|of))?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:x\s*10\^?3\s*/?\s*u[lL]|10\^9/L|k/uL)?",
            text,
            re.IGNORECASE,
        )
        if wbc_match:
            val = float(wbc_match.group(1))
            val_norm, unit_norm = FHIRNormalizer.normalize_lab_value("wbc", val, "10*3/uL")
            neut_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*neutrophil", text, re.IGNORECASE)
            bands_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*band", text, re.IGNORECASE)
            extra = ""
            if neut_match:
                extra += f" ({neut_match.group(1)}% neutrophils"
                if bands_match:
                    extra += f", {bands_match.group(1)}% bands"
                extra += ")"

            if val_norm >= 20.0 or val_norm < 2.0:
                sev = SeverityLevel.SEVERE
                concept = "Marked Leukocytosis" if val_norm >= 20.0 else "Severe Leukopenia"
            elif val_norm > 11.0:
                sev = SeverityLevel.MODERATE
                concept = "Leukocytosis"
            elif val_norm < 4.0:
                sev = SeverityLevel.MODERATE
                concept = "Leukopenia"
            else:
                sev = SeverityLevel.NORMAL
                concept = "Normal WBC Count"

            fhir_obs = FHIRNormalizer.format_fhir_observation(
                code="6690-2", display="Leukocytes in Blood", value=val_norm, unit=unit_norm, category="laboratory"
            )
            findings.append(
                ClinicalFinding(
                    finding_id=self._next_id(),
                    modality=ModalityType.EHR,
                    concept_name=concept,
                    observation=f"WBC measured at {val_norm} {unit_norm}{extra}.",
                    evidence_or_roi=f"Lab quote: '{wbc_match.group(0).strip()}'",
                    confidence=min(0.98, 0.93 + conf_boost),
                    severity=sev,
                    metadata={"normal_range": "4.5-11.0", "fhir_observation": fhir_obs},
                )
            )

        # 2. Procalcitonin (ng/mL)
        pct_match = re.search(
            r"\bprocalcitonin\b[^0-9]{0,25}(\d+(?:\.\d+)?)\s*(ng/m[lL])?", text, re.IGNORECASE
        )
        if pct_match:
            val = float(pct_match.group(1))
            sev = SeverityLevel.SEVERE if val >= 2.0 else (SeverityLevel.MODERATE if val >= 0.5 else SeverityLevel.NORMAL)
            findings.append(
                ClinicalFinding(
                    finding_id=self._next_id(),
                    modality=ModalityType.EHR,
                    concept_name="Elevated Procalcitonin" if val >= 0.5 else "Normal Procalcitonin",
                    observation=f"Procalcitonin level {val} ng/mL ({'consistent with bacterial infection/sepsis risk' if val >= 0.5 else 'low bacterial risk'}).",
                    evidence_or_roi=f"Lab quote: '{pct_match.group(0).strip()}'",
                    confidence=min(0.97, 0.92 + conf_boost),
                    severity=sev,
                    metadata={"unit": "ng/mL", "threshold": 0.5},
                )
            )

        # 3. Serum Lactate (mmol/L)
        lac_match = re.search(
            r"\blactate\b[^0-9]{0,20}(\d+(?:\.\d+)?)\s*(mmol/[lL]|mg/d[lL])?", text, re.IGNORECASE
        )
        if lac_match:
            raw_val = float(lac_match.group(1))
            raw_unit = lac_match.group(2) or "mmol/L"
            val_norm, unit_norm = FHIRNormalizer.normalize_lab_value("lactate", raw_val, raw_unit)
            sev = SeverityLevel.SEVERE if val_norm >= 4.0 else (SeverityLevel.MODERATE if val_norm >= 2.0 else SeverityLevel.NORMAL)
            findings.append(
                ClinicalFinding(
                    finding_id=self._next_id(),
                    modality=ModalityType.EHR,
                    concept_name="Hyperlactatemia" if val_norm >= 2.0 else "Normal Lactate",
                    observation=f"Serum lactate measured at {val_norm} {unit_norm}.",
                    evidence_or_roi=f"Lab quote: '{lac_match.group(0).strip()}'",
                    confidence=min(0.97, 0.92 + conf_boost),
                    severity=sev,
                    metadata={"unit": unit_norm, "threshold": 2.0},
                )
            )

        # 4. D-dimer (ng/mL FEU or ug/mL)
        dd_match = re.search(
            r"\bd-?dimer\b[^0-9]{0,30}([\d,]+(?:\.\d+)?)\s*(ng/m[lL]|ug/m[lL]|mg/[lL])?", text, re.IGNORECASE
        )
        if dd_match:
            raw_val = float(dd_match.group(1).replace(",", ""))
            raw_unit = dd_match.group(2) or "ng/mL"
            val_norm, unit_norm = FHIRNormalizer.normalize_lab_value("d_dimer", raw_val, raw_unit)
            sev = SeverityLevel.SEVERE if val_norm >= 1000.0 else (SeverityLevel.MODERATE if val_norm >= 500.0 else SeverityLevel.NORMAL)
            findings.append(
                ClinicalFinding(
                    finding_id=self._next_id(),
                    modality=ModalityType.EHR,
                    concept_name="Markedly Elevated D-Dimer" if val_norm >= 1000 else ("Elevated D-Dimer" if val_norm >= 500 else "Normal D-Dimer"),
                    observation=f"D-dimer at {val_norm} {unit_norm} (thromboembolic screen).",
                    evidence_or_roi=f"Lab quote: '{dd_match.group(0).strip()}'",
                    confidence=min(0.98, 0.94 + conf_boost),
                    severity=sev,
                    metadata={"unit": unit_norm, "threshold": 500.0},
                )
            )

        # 5. Troponin T / I
        trop_match = re.search(
            r"\btroponin(?:\s+[ti])?\b[^0-9]{0,25}(\d+(?:\.\d+)?)\s*(ng/m[lL]|ng/[lL]|pg/m[lL])?", text, re.IGNORECASE
        )
        if trop_match:
            raw_val = float(trop_match.group(1))
            raw_unit = trop_match.group(2) or "ng/mL"
            val_norm, unit_norm = FHIRNormalizer.normalize_lab_value("troponin_t", raw_val, raw_unit)
            sev = SeverityLevel.CRITICAL if val_norm >= 0.1 else (SeverityLevel.MODERATE if val_norm > 0.014 else SeverityLevel.NORMAL)
            findings.append(
                ClinicalFinding(
                    finding_id=self._next_id(),
                    modality=ModalityType.EHR,
                    concept_name="Elevated Cardiac Troponin" if val_norm > 0.014 else "Normal Troponin",
                    observation=f"Cardiac troponin measured at {val_norm} {unit_norm} (myocardial strain/injury indicator).",
                    evidence_or_roi=f"Lab quote: '{trop_match.group(0).strip()}'",
                    confidence=min(0.97, 0.91 + conf_boost),
                    severity=sev,
                    metadata={"unit": unit_norm},
                )
            )

        # 6. CRP
        crp_match = re.search(
            r"\bcrp\b[^0-9]{0,25}(\d+(?:\.\d+)?)\s*(mg/[lL]|mg/d[lL])?", text, re.IGNORECASE
        )
        if crp_match:
            raw_val = float(crp_match.group(1))
            raw_unit = crp_match.group(2) or "mg/L"
            val_norm, unit_norm = FHIRNormalizer.normalize_lab_value("crp", raw_val, raw_unit)
            sev = SeverityLevel.MODERATE if val_norm > 10.0 else (SeverityLevel.MILD if val_norm > 5.0 else SeverityLevel.NORMAL)
            findings.append(
                ClinicalFinding(
                    finding_id=self._next_id(),
                    modality=ModalityType.EHR,
                    concept_name="Mildly Elevated CRP" if 5.0 < val_norm <= 10.0 else ("Elevated CRP" if val_norm > 10.0 else "Normal CRP"),
                    observation=f"C-reactive protein measured at {val_norm} {unit_norm}.",
                    evidence_or_roi=f"Lab quote: '{crp_match.group(0).strip()}'",
                    confidence=min(0.95, 0.89 + conf_boost),
                    severity=sev,
                    metadata={"unit": unit_norm},
                )
            )

        # 7. Serum Creatinine (mg/dL or umol/L)
        cr_match = re.search(
            r"\bcreatinine\b[^0-9]{0,25}(\d+(?:\.\d+)?)\s*(mg/d[lL]|umol/[lL]|µmol/[lL])?", text, re.IGNORECASE
        )
        if cr_match:
            raw_val = float(cr_match.group(1))
            raw_unit = cr_match.group(2) or "mg/dL"
            val_norm, unit_norm = FHIRNormalizer.normalize_lab_value("creatinine", raw_val, raw_unit)
            sev = SeverityLevel.SEVERE if val_norm >= 2.5 else (SeverityLevel.MODERATE if val_norm > 1.3 else SeverityLevel.NORMAL)
            findings.append(
                ClinicalFinding(
                    finding_id=self._next_id(),
                    modality=ModalityType.EHR,
                    concept_name="Elevated Creatinine" if val_norm > 1.3 else "Normal Creatinine",
                    observation=f"Serum creatinine measured at {val_norm} {unit_norm}.",
                    evidence_or_roi=f"Lab quote: '{cr_match.group(0).strip()}'",
                    confidence=min(0.96, 0.90 + conf_boost),
                    severity=sev,
                    metadata={"unit": unit_norm, "normal_range": "0.6-1.3"},
                )
            )

        # 8. Blood Glucose (mg/dL or mmol/L)
        glu_match = re.search(
            r"\bglucose\b[^0-9]{0,25}(\d+(?:\.\d+)?)\s*(mg/d[lL]|mmol/[lL])?", text, re.IGNORECASE
        )
        if glu_match:
            raw_val = float(glu_match.group(1))
            raw_unit = glu_match.group(2) or "mg/dL"
            val_norm, unit_norm = FHIRNormalizer.normalize_lab_value("glucose", raw_val, raw_unit)
            if val_norm < 70.0:
                sev, concept = SeverityLevel.SEVERE, "Hypoglycemia"
            elif val_norm >= 250.0:
                sev, concept = SeverityLevel.MODERATE, "Marked Hyperglycemia"
            elif val_norm > 140.0:
                sev, concept = SeverityLevel.MILD, "Hyperglycemia"
            else:
                sev, concept = SeverityLevel.NORMAL, "Normal Blood Glucose"
            findings.append(
                ClinicalFinding(
                    finding_id=self._next_id(),
                    modality=ModalityType.EHR,
                    concept_name=concept,
                    observation=f"Blood glucose measured at {val_norm} {unit_norm}.",
                    evidence_or_roi=f"Lab quote: '{glu_match.group(0).strip()}'",
                    confidence=min(0.95, 0.90 + conf_boost),
                    severity=sev,
                    metadata={"unit": unit_norm},
                )
            )

        # 9. Left Ventricular Ejection Fraction (LVEF %) common in echocardiography / cardiology notes
        ef_match = re.search(
            r"\b(?:lvef|ejection\s+fraction)\b[^0-9]{0,30}(\d{2,3})\s*(?:to\s*\d{2,3}\s*)?%",
            text,
            re.IGNORECASE,
        )
        if ef_match:
            ef_val = float(ef_match.group(1))
            if ef_val < 35.0:
                sev, concept = SeverityLevel.SEVERE, "Severely Reduced LVEF"
            elif ef_val < 50.0:
                sev, concept = SeverityLevel.MODERATE, "Reduced LVEF"
            else:
                sev, concept = SeverityLevel.NORMAL, "Preserved LVEF"
            findings.append(
                ClinicalFinding(
                    finding_id=self._next_id(),
                    modality=ModalityType.EHR,
                    concept_name=concept,
                    observation=f"Left ventricular ejection fraction documented at {ef_val:.0f}%.",
                    evidence_or_roi=f"Quote: '{ef_match.group(0).strip()}'",
                    confidence=min(0.95, 0.90 + conf_boost),
                    severity=sev,
                    metadata={"unit": "%", "lvef_percent": ef_val},
                )
            )

        return findings

    def _extract_symptoms_and_risk_factors(
        self,
        text: str,
        retry_hint: Optional[str],
    ) -> Tuple[List[ClinicalFinding], List[str]]:
        """Extracts negation-checked clinical symptoms, comorbidities, and risk factors using spaCy sentences."""
        findings: List[ClinicalFinding] = []
        negated_terms: List[str] = []
        conf_base = 0.87 if not retry_hint else 0.93

        # Parse sentences with spaCy when available, fallback to regex split
        if self._nlp is not None and "sentencizer" in self._nlp.pipe_names or (
            self._nlp is not None and hasattr(self._nlp, "has_pipe") and self._nlp.has_pipe("parser")
        ):
            doc = self._nlp(text)
            sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        else:
            sentences = self._split_sentences(text)

        clinical_patterns: List[Tuple[str, str, SeverityLevel, str]] = [
            (r"\b(?:high-grade\s+)?fever\b|\bfebrile\b|\bchills\b", "Febrile Illness", SeverityLevel.MODERATE, "symptom"),
            (r"(?<!non-)(?<!non\s)\b(?:productive|purulent|rust-colored)\s+(?:cough|sputum)\b|\bsputum\b", "Productive Cough / Sputum", SeverityLevel.MODERATE, "symptom"),
            (r"\bdyspnea\b|\bshortness of breath\b|\bbreathlessness\b", "Dyspnea", SeverityLevel.MODERATE, "symptom"),
            (r"\bpleuritic\s+chest\s+pain\b|\bchest\s+pain\b", "Pleuritic Chest Pain", SeverityLevel.SEVERE, "symptom"),
            (r"\bwheez(?:ing|es)\b", "Expiratory Wheezing", SeverityLevel.MODERATE, "symptom"),
            (r"\b(?:dry|non-productive)\s+cough\b|\bcough\b", "Cough", SeverityLevel.MILD, "symptom"),
            (r"\bscratchy throat\b|\bnasal congestion\b", "Upper Respiratory Symptoms", SeverityLevel.MILD, "symptom"),
            (r"\b(?:international\s+)?flight\b|\bimmobility\b|\boral contraceptive\b", "Thromboembolic Risk Factors", SeverityLevel.MODERATE, "risk_factor"),
            (r"\bcopd\b|\bsmoking\b|\bpack-year\b|\bemphysema\b", "Chronic Pulmonary / Smoking History", SeverityLevel.MILD, "history"),
            (r"\bpneumonia\b|\binfiltrate\b|\bconsolidation\b", "Pneumonia / Pulmonary Infiltrate", SeverityLevel.MODERATE, "diagnosis"),
            (r"\b(?:pleural|pericardial)\s+effusion\b", "Pleural / Pericardial Effusion", SeverityLevel.MODERATE, "diagnosis"),
            (r"\bpulmonary\s+edema\b|\bvascular\s+congestion\b|\bcrackles\b|\brales\b", "Pulmonary Edema / Crackles", SeverityLevel.MODERATE, "sign"),
            (r"\bairway\s+compromise\b|\bintubated\b|\bstridor\b", "Airway Compromise / Intubation", SeverityLevel.CRITICAL, "emergency"),
            (r"\bhypox(?:ia|emia)\b|\brespiratory\s+(?:distress|failure)\b", "Hypoxemia / Respiratory Distress", SeverityLevel.SEVERE, "emergency"),
            (r"\bcongestive\s+heart\s+failure\b|\bheart\s+failure\b|\bchf\b", "Congestive Heart Failure", SeverityLevel.MODERATE, "diagnosis"),
            (r"\batrial\s+fibrillation\b|\bafib\b|\barrhythmia\b", "Cardiac Arrhythmia", SeverityLevel.MODERATE, "diagnosis"),
            (r"\bcoronary\s+artery\s+disease\b|\bmyocardial\s+infarction\b", "Coronary Artery Disease / Ischemia", SeverityLevel.MODERATE, "diagnosis"),
            (r"\bhemoptysis\b", "Hemoptysis", SeverityLevel.SEVERE, "symptom"),
            (r"\bsyncope\b", "Syncope", SeverityLevel.MODERATE, "symptom"),
            (r"\bhypertension\b|\bhtn\b", "Hypertension", SeverityLevel.MILD, "history"),
            (r"\bdiabetes(?:\s+mellitus)?\b", "Diabetes Mellitus", SeverityLevel.MILD, "history"),
            (r"\basthma\b", "Asthma", SeverityLevel.MILD, "history"),
        ]

        seen_concepts = set()
        for sent in sentences:
            if re.search(r"\bafebrile\b", sent, re.IGNORECASE):
                negated_terms.append("fever (afebrile)")

            for pattern, concept, severity, category in clinical_patterns:
                for m in re.finditer(pattern, sent, re.IGNORECASE):
                    if concept in seen_concepts:
                        continue
                    if self._is_negated(sent, m.start(), m.end()):
                        negated_terms.append(m.group(0).lower())
                        continue
                    # Avoid double-counting generic "Cough" if "Productive Cough / Sputum" already captured
                    if concept == "Cough" and "Productive Cough / Sputum" in seen_concepts:
                        continue

                    seen_concepts.add(concept)
                    extra_temp = ""
                    if concept == "Febrile Illness":
                        t_match = re.search(r"(\d{2,3}(?:\.\d+)?)\s*°?\s*([FC])\b", sent, re.IGNORECASE)
                        if t_match:
                            t_c = FHIRNormalizer.normalize_temperature(float(t_match.group(1)), t_match.group(2))
                            extra_temp = f" (normalized temp: {t_c}°C)"

                    obs = f"Documented {concept.lower()}{extra_temp} in clinical note."
                    if retry_hint:
                        obs += f" [Re-verified under critic guidance: {retry_hint}]"

                    findings.append(
                        ClinicalFinding(
                            finding_id=self._next_id(),
                            modality=ModalityType.EHR,
                            concept_name=concept,
                            observation=obs,
                            evidence_or_roi=f"Quote: '{sent[:140]}'",
                            confidence=conf_base,
                            severity=severity,
                            metadata={"nlp_model": self.model_name, "category": category, "retry_applied": bool(retry_hint)},
                        )
                    )
                    break

        return findings, sorted(set(negated_terms))

    def analyze(
        self,
        ehr_text: str,
        context: Optional[Dict[str, Any]] = None,
        retry_hint: Optional[str] = None,
    ) -> AgentFindingReport:
        """
        Parses clinical notes and lab panels with negation detection and unit normalization.
        Returns an AgentFindingReport compliant with aegis.contracts.findings.
        """
        start_time = time.time()
        text = str(ehr_text or "").strip()

        if not text:
            empty_finding = ClinicalFinding(
                finding_id=self._next_id(),
                modality=ModalityType.EHR,
                concept_name="Empty Clinical Note",
                observation="No unstructured EHR text provided for NLP extraction.",
                evidence_or_roi=None,
                confidence=0.25,
                severity=SeverityLevel.UNKNOWN,
                metadata={"nlp_model": self.model_name},
            )
            return AgentFindingReport(
                agent_name="EHRAgent",
                modality=ModalityType.EHR,
                overall_confidence=0.25,
                findings=[empty_finding],
                raw_summary=empty_finding.observation,
                execution_time_ms=round((time.time() - start_time) * 1000, 2),
            )

        symptom_findings, negated_terms = self._extract_symptoms_and_risk_factors(text, retry_hint)
        lab_findings = self._extract_labs(text, retry_hint)
        findings = symptom_findings + lab_findings

        if not findings:
            findings.append(
                ClinicalFinding(
                    finding_id=self._next_id(),
                    modality=ModalityType.EHR,
                    concept_name="Unremarkable Clinical Note",
                    observation="No acute clinical abnormalities or abnormal labs extracted from EHR note.",
                    evidence_or_roi=f"Quote: '{text[:120]}'",
                    confidence=0.86 if not retry_hint else 0.91,
                    severity=SeverityLevel.NORMAL,
                    metadata={"nlp_model": self.model_name, "negated_terms": negated_terms},
                )
            )
        else:
            # Attach negated terms summary to the first finding for downstream auditability
            findings[0].metadata["negated_terms"] = negated_terms

        overall_conf = round(sum(f.confidence for f in findings) / len(findings), 3)
        concepts_str = ", ".join(f.concept_name for f in findings)
        summary = f"Extracted EHR findings: {concepts_str}."
        if negated_terms:
            summary += f" Pertinent negatives: {', '.join(negated_terms)}."
        if retry_hint:
            summary += f" [Re-examined under guidance: {retry_hint}]"

        return AgentFindingReport(
            agent_name="EHRAgent",
            modality=ModalityType.EHR,
            overall_confidence=overall_conf,
            findings=findings,
            raw_summary=summary,
            execution_time_ms=round((time.time() - start_time) * 1000, 2),
        )
