"""
Vitals Agent (Time-Series Analysis & Physiologic Telemetry)
Owner: Sanjoli Vaibhav
Extracts anomalies, trend slopes, shock index, and FHIR observations from snapshot or continuous vitals streams.
"""

import os
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from aegis.contracts.findings import AgentFindingReport, ClinicalFinding, ModalityType, SeverityLevel
from aegis.ingestion.fhir_normalizer import FHIRNormalizer


class VitalsAgent:
    """Specialized time-series & telemetry analysis agent for physiologic monitoring."""

    def __init__(self, model_name: str = "Physio-TimeSeries-SignalNet"):
        self.model_name = model_name
        self._counter = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"F-VIT-{self._counter:04d}"

    @staticmethod
    def _coerce_to_series_and_latest(
        vitals_stream: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame, str],
    ) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        """
        Accepts:
          - Snapshot dict (e.g., {"heart_rate": 118, "spo2_percent": 88, ...})
          - Dict of time-series lists (e.g., {"spo2": [96, 94, 89], "hr": [95, 108, 118]})
          - List of vital-sign sample dicts
          - pandas.DataFrame
          - File path to PhysioNet .psv or .csv telemetry
        Returns (optional_dataframe, latest_normalized_dict).
        """
        df: Optional[pd.DataFrame] = None

        if isinstance(vitals_stream, str) and os.path.exists(vitals_stream):
            sep = "|" if vitals_stream.lower().endswith(".psv") else ","
            df = pd.read_csv(vitals_stream, sep=sep)
        elif isinstance(vitals_stream, pd.DataFrame):
            df = vitals_stream.copy()
        elif isinstance(vitals_stream, list) and vitals_stream and isinstance(vitals_stream[0], dict):
            df = pd.DataFrame(vitals_stream)
        elif isinstance(vitals_stream, dict):
            has_seq = any(isinstance(v, (list, tuple, np.ndarray, pd.Series)) for v in vitals_stream.values())
            if has_seq:
                max_len = max(
                    len(v) for v in vitals_stream.values() if isinstance(v, (list, tuple, np.ndarray, pd.Series))
                )
                expanded = {
                    k: (list(v) if isinstance(v, (list, tuple, np.ndarray, pd.Series)) else [v] * max_len)
                    for k, v in vitals_stream.items()
                }
                df = pd.DataFrame(expanded)
            else:
                return None, FHIRNormalizer.normalize_vitals_dict(vitals_stream)

        if df is not None and not df.empty:
            # Normalize column names and use last valid row for snapshot assessment
            col_rename = {
                "HR": "heart_rate",
                "hr": "heart_rate",
                "heartrate": "heart_rate",
                "O2Sat": "spo2_percent",
                "o2sat": "spo2_percent",
                "spo2": "spo2_percent",
                "SBP": "blood_pressure_systolic",
                "sbp": "blood_pressure_systolic",
                "DBP": "blood_pressure_diastolic",
                "dbp": "blood_pressure_diastolic",
                "Resp": "respiratory_rate",
                "resp": "respiratory_rate",
                "resprate": "respiratory_rate",
                "rr": "respiratory_rate",
                "Temp": "temperature_c",
                "temp": "temperature_c",
                "temperature": "temperature",
            }
            df = df.rename(columns={c: col_rename.get(c, c) for c in df.columns})
            latest_raw: Dict[str, Any] = {}
            for col in df.columns:
                non_null = df[col].dropna()
                if not non_null.empty:
                    val = non_null.iloc[-1]
                    latest_raw[col] = val.item() if hasattr(val, "item") else val
            return df, FHIRNormalizer.normalize_vitals_dict(latest_raw)

        return None, {}

    @staticmethod
    def _compute_trend_stats(df: Optional[pd.DataFrame], column: str) -> Dict[str, Any]:
        """Computes mean, min, max, std, and linear trend slope for a time-series channel."""
        if df is None or column not in df.columns:
            return {}
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if len(series) < 2:
            return {}
        x = np.arange(len(series), dtype=np.float64)
        slope = float(np.polyfit(x, series.to_numpy(dtype=np.float64), 1)[0])
        return {
            "samples": int(len(series)),
            "mean": round(float(series.mean()), 2),
            "min": round(float(series.min()), 2),
            "max": round(float(series.max()), 2),
            "std": round(float(series.std(ddof=0)), 2),
            "slope_per_sample": round(slope, 3),
        }

    def analyze(
        self,
        vitals_stream: Any,
        context: Optional[Dict[str, Any]] = None,
        retry_hint: Optional[str] = None,
    ) -> AgentFindingReport:
        """
        Processes snapshot or continuous vitals telemetry, detects physiological anomalies,
        computes Shock Index / MAP / trends, and attaches FHIR R4 Observation payloads.
        """
        start_time = time.time()
        df, norm = self._coerce_to_series_and_latest(vitals_stream)
        conf_boost = 0.04 if retry_hint else 0.0

        if not norm:
            empty_finding = ClinicalFinding(
                finding_id=self._next_id(),
                modality=ModalityType.VITALS,
                concept_name="Missing Telemetry Data",
                observation="No vital sign telemetry channels available for physiologic evaluation.",
                evidence_or_roi="Telemetry: empty",
                confidence=0.25,
                severity=SeverityLevel.UNKNOWN,
                metadata={"model": self.model_name},
            )
            return AgentFindingReport(
                agent_name="VitalsAgent",
                modality=ModalityType.VITALS,
                overall_confidence=0.25,
                findings=[empty_finding],
                raw_summary=empty_finding.observation,
                execution_time_ms=round((time.time() - start_time) * 1000, 2),
            )

        findings: List[ClinicalFinding] = []
        o2_device = str(norm.get("o2_device", "Room Air"))
        is_copd_baseline = "baseline" in o2_device.lower()
        window_label = f"Time-Series ({len(df)} samples)" if df is not None else "Telemetry Snapshot [T-0m]"
        fhir_observations = FHIRNormalizer.build_vitals_fhir_observations(norm)

        # 1. Oxygenation (SpO2)
        if "spo2_percent" in norm:
            spo2 = norm["spo2_percent"]
            spo2_trend = self._compute_trend_stats(df, "spo2_percent")
            desat_count = int((pd.to_numeric(df["spo2_percent"], errors="coerce") < 90).sum()) if (df is not None and "spo2_percent" in df.columns) else (1 if spo2 < 90 else 0)
            trend_note = f" (min={spo2_trend['min']}%, slope={spo2_trend['slope_per_sample']}/sample)" if spo2_trend else ""

            if spo2 < 85.0:
                findings.append(
                    ClinicalFinding(
                        finding_id=self._next_id(),
                        modality=ModalityType.VITALS,
                        concept_name="Critical Hypoxemia",
                        observation=f"Critical oxygen desaturation with SpO2 {spo2}% on {o2_device}{trend_note}.",
                        evidence_or_roi=window_label,
                        confidence=min(0.99, 0.95 + conf_boost),
                        severity=SeverityLevel.CRITICAL,
                        metadata={"spo2_percent": spo2, "o2_device": o2_device, "desaturation_events": desat_count, "trend": spo2_trend},
                    )
                )
            elif spo2 < 90.0:
                findings.append(
                    ClinicalFinding(
                        finding_id=self._next_id(),
                        modality=ModalityType.VITALS,
                        concept_name="Hypoxemia",
                        observation=f"Acute hypoxemia with resting SpO2 {spo2}% on {o2_device}{trend_note}.",
                        evidence_or_roi=window_label,
                        confidence=min(0.98, 0.93 + conf_boost),
                        severity=SeverityLevel.SEVERE,
                        metadata={"spo2_percent": spo2, "o2_device": o2_device, "desaturation_events": desat_count, "requires_o2": True, "trend": spo2_trend},
                    )
                )
            elif spo2 <= 94.0:
                sev = SeverityLevel.MODERATE if not is_copd_baseline or spo2 < 92.0 else SeverityLevel.MILD
                findings.append(
                    ClinicalFinding(
                        finding_id=self._next_id(),
                        modality=ModalityType.VITALS,
                        concept_name="Borderline Hypoxemia (SpO2)",
                        observation=f"Mild-to-moderate oxygen desaturation with SpO2 {spo2}% on {o2_device}{trend_note}.",
                        evidence_or_roi=window_label,
                        confidence=min(0.96, 0.90 + conf_boost),
                        severity=sev,
                        metadata={"spo2_percent": spo2, "o2_device": o2_device, "trend": spo2_trend},
                    )
                )

        # 2. Respiratory Rate
        if "respiratory_rate" in norm:
            rr = norm["respiratory_rate"]
            rr_trend = self._compute_trend_stats(df, "respiratory_rate")
            if rr <= 8:
                findings.append(
                    ClinicalFinding(
                        finding_id=self._next_id(),
                        modality=ModalityType.VITALS,
                        concept_name="Severe Bradypnea",
                        observation=f"Respiratory rate critically depressed at {rr:.0f} breaths/min.",
                        evidence_or_roi=window_label,
                        confidence=min(0.98, 0.93 + conf_boost),
                        severity=SeverityLevel.CRITICAL,
                        metadata={"respiratory_rate": rr, "trend": rr_trend},
                    )
                )
            elif rr >= 24:
                findings.append(
                    ClinicalFinding(
                        finding_id=self._next_id(),
                        modality=ModalityType.VITALS,
                        concept_name="Tachypnea",
                        observation=f"Marked tachypnea with respiratory rate elevated at {rr:.0f} breaths/min.",
                        evidence_or_roi=window_label,
                        confidence=min(0.97, 0.92 + conf_boost),
                        severity=SeverityLevel.SEVERE,
                        metadata={"respiratory_rate": rr, "trend": rr_trend},
                    )
                )
            elif rr > 20:
                findings.append(
                    ClinicalFinding(
                        finding_id=self._next_id(),
                        modality=ModalityType.VITALS,
                        concept_name="Mild Tachypnea",
                        observation=f"Respiratory rate mildly elevated at {rr:.0f} breaths/min.",
                        evidence_or_roi=window_label,
                        confidence=min(0.95, 0.89 + conf_boost),
                        severity=SeverityLevel.MODERATE,
                        metadata={"respiratory_rate": rr, "trend": rr_trend},
                    )
                )

        # 3. Heart Rate & ECG Rhythm Telemetry
        if "heart_rate" in norm:
            hr = norm["heart_rate"]
            hr_trend = self._compute_trend_stats(df, "heart_rate")
            if hr >= 130 or hr <= 40:
                concept = "Severe Tachycardia" if hr >= 130 else "Severe Bradycardia"
                findings.append(
                    ClinicalFinding(
                        finding_id=self._next_id(),
                        modality=ModalityType.VITALS,
                        concept_name=concept,
                        observation=f"Heart rate critically abnormal at {hr:.0f} bpm.",
                        evidence_or_roi="ECG Telemetry",
                        confidence=min(0.97, 0.92 + conf_boost),
                        severity=SeverityLevel.SEVERE,
                        metadata={"heart_rate": hr, "trend": hr_trend},
                    )
                )
            elif hr > 100:
                sev = SeverityLevel.MODERATE if hr >= 110 else SeverityLevel.MILD
                findings.append(
                    ClinicalFinding(
                        finding_id=self._next_id(),
                        modality=ModalityType.VITALS,
                        concept_name="Sinus Tachycardia",
                        observation=f"Heart rate elevated at {hr:.0f} bpm on continuous telemetry.",
                        evidence_or_roi="ECG Lead II",
                        confidence=min(0.96, 0.91 + conf_boost),
                        severity=sev,
                        metadata={"heart_rate": hr, "trend": hr_trend},
                    )
                )

        # 4. Blood Pressure, MAP & Shock Index
        sbp = norm.get("blood_pressure_systolic")
        dbp = norm.get("blood_pressure_diastolic")
        map_val = norm.get("mean_arterial_pressure")
        shock_idx = norm.get("shock_index")

        if sbp is not None and (sbp < 90 or (map_val is not None and map_val < 65)):
            findings.append(
                ClinicalFinding(
                    finding_id=self._next_id(),
                    modality=ModalityType.VITALS,
                    concept_name="Hypotension",
                    observation=f"Hypotension detected (BP {sbp:.0f}/{dbp:.0f} mmHg, MAP {map_val} mmHg).",
                    evidence_or_roi="NIBP / Arterial Line",
                    confidence=min(0.98, 0.94 + conf_boost),
                    severity=SeverityLevel.CRITICAL,
                    metadata={"sbp": sbp, "dbp": dbp, "map": map_val},
                )
            )
        elif shock_idx is not None and shock_idx >= 1.0:
            findings.append(
                ClinicalFinding(
                    finding_id=self._next_id(),
                    modality=ModalityType.VITALS,
                    concept_name="Elevated Shock Index",
                    observation=f"Shock Index elevated at {shock_idx:.2f} (HR/SBP; BP {sbp:.0f}/{dbp:.0f} mmHg), indicating hemodynamic strain.",
                    evidence_or_roi="Hemodynamic Composite",
                    confidence=min(0.96, 0.91 + conf_boost),
                    severity=SeverityLevel.SEVERE,
                    metadata={"shock_index": shock_idx, "sbp": sbp, "map": map_val},
                )
            )
        elif sbp is not None and sbp >= 140:
            sev = SeverityLevel.SEVERE if sbp >= 180 else SeverityLevel.MILD
            findings.append(
                ClinicalFinding(
                    finding_id=self._next_id(),
                    modality=ModalityType.VITALS,
                    concept_name="Elevated Blood Pressure",
                    observation=f"Elevated systolic blood pressure at {sbp:.0f}/{dbp or 0:.0f} mmHg.",
                    evidence_or_roi="NIBP Cuff",
                    confidence=min(0.95, 0.90 + conf_boost),
                    severity=sev,
                    metadata={"sbp": sbp, "dbp": dbp, "map": map_val},
                )
            )

        # 5. Core Temperature (normalized to Celsius)
        if "temperature_c" in norm:
            temp_c = norm["temperature_c"]
            if temp_c >= 38.5:
                findings.append(
                    ClinicalFinding(
                        finding_id=self._next_id(),
                        modality=ModalityType.VITALS,
                        concept_name="Pyrexia / High Fever",
                        observation=f"Core temperature elevated at {temp_c:.1f}°C.",
                        evidence_or_roi="Thermometry",
                        confidence=min(0.97, 0.93 + conf_boost),
                        severity=SeverityLevel.MODERATE,
                        metadata={"temperature_c": temp_c},
                    )
                )
            elif temp_c >= 37.8:
                findings.append(
                    ClinicalFinding(
                        finding_id=self._next_id(),
                        modality=ModalityType.VITALS,
                        concept_name="Low-Grade Fever",
                        observation=f"Temperature mildly elevated at {temp_c:.1f}°C.",
                        evidence_or_roi="Thermometry",
                        confidence=min(0.95, 0.90 + conf_boost),
                        severity=SeverityLevel.MILD,
                        metadata={"temperature_c": temp_c},
                    )
                )
            elif temp_c < 35.0:
                findings.append(
                    ClinicalFinding(
                        finding_id=self._next_id(),
                        modality=ModalityType.VITALS,
                        concept_name="Hypothermia",
                        observation=f"Core temperature abnormally low at {temp_c:.1f}°C.",
                        evidence_or_roi="Thermometry",
                        confidence=min(0.97, 0.92 + conf_boost),
                        severity=SeverityLevel.SEVERE,
                        metadata={"temperature_c": temp_c},
                    )
                )

        # 6. Normal baseline when no anomalies triggered
        if not findings:
            findings.append(
                ClinicalFinding(
                    finding_id=self._next_id(),
                    modality=ModalityType.VITALS,
                    concept_name="Vital Signs Within Normal Limits",
                    observation=(
                        f"Physiologic telemetry stable: HR {norm.get('heart_rate', 'N/A')} bpm, "
                        f"SpO2 {norm.get('spo2_percent', 'N/A')}%, "
                        f"RR {norm.get('respiratory_rate', 'N/A')}/min, "
                        f"Temp {norm.get('temperature_c', 'N/A')}°C."
                    ),
                    evidence_or_roi=window_label,
                    confidence=min(0.98, 0.94 + conf_boost),
                    severity=SeverityLevel.NORMAL,
                    metadata={"normalized_vitals": norm, "fhir_observations": fhir_observations},
                )
            )
        else:
            findings[0].metadata["normalized_vitals"] = norm
            findings[0].metadata["fhir_observations"] = fhir_observations

        overall_conf = round(sum(f.confidence for f in findings) / len(findings), 3)
        summary = " | ".join(f.observation for f in findings)
        if retry_hint:
            summary += f" [Re-evaluated under guidance: {retry_hint}]"

        return AgentFindingReport(
            agent_name="VitalsAgent",
            modality=ModalityType.VITALS,
            overall_confidence=overall_conf,
            findings=findings,
            raw_summary=summary,
            execution_time_ms=round((time.time() - start_time) * 1000, 2),
        )
