"""
FHIR Unit Normalization & Standardizer
Owner: Sanjoli Vaibhav
Ensures all continuous signals, lab units, and imaging parameters align with standard FHIR conventions.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


# Standard LOINC & UCUM mappings for vital signs and critical care labs
LOINC_REGISTRY: Dict[str, Dict[str, str]] = {
    "heart_rate": {"code": "8867-4", "display": "Heart rate", "unit": "/min", "category": "vital-signs"},
    "respiratory_rate": {"code": "9279-1", "display": "Respiratory rate", "unit": "/min", "category": "vital-signs"},
    "spo2": {"code": "59408-5", "display": "Oxygen saturation in Arterial blood by Pulse oximetry", "unit": "%", "category": "vital-signs"},
    "blood_pressure_systolic": {"code": "8480-6", "display": "Systolic blood pressure", "unit": "mm[Hg]", "category": "vital-signs"},
    "blood_pressure_diastolic": {"code": "8462-4", "display": "Diastolic blood pressure", "unit": "mm[Hg]", "category": "vital-signs"},
    "mean_arterial_pressure": {"code": "8478-0", "display": "Mean blood pressure", "unit": "mm[Hg]", "category": "vital-signs"},
    "temperature_c": {"code": "8310-5", "display": "Body temperature", "unit": "Cel", "category": "vital-signs"},
    "wbc": {"code": "6690-2", "display": "Leukocytes [#/volume] in Blood", "unit": "10*3/uL", "category": "laboratory"},
    "lactate": {"code": "2524-7", "display": "Lactate [Moles/volume] in Serum or Plasma", "unit": "mmol/L", "category": "laboratory"},
    "procalcitonin": {"code": "33959-8", "display": "Procalcitonin [Mass/volume] in Serum or Plasma", "unit": "ng/mL", "category": "laboratory"},
    "d_dimer": {"code": "48065-7", "display": "Fibrin D-dimer FEU [Mass/volume] in Platelet poor plasma", "unit": "ng/mL", "category": "laboratory"},
    "troponin_t": {"code": "6598-7", "display": "Troponin T.cardiac [Mass/volume] in Serum or Plasma", "unit": "ng/mL", "category": "laboratory"},
    "crp": {"code": "1988-5", "display": "C reactive protein [Mass/volume] in Serum or Plasma", "unit": "mg/L", "category": "laboratory"},
    "glucose": {"code": "2345-7", "display": "Glucose [Mass/volume] in Serum or Plasma", "unit": "mg/dL", "category": "laboratory"},
    "creatinine": {"code": "2160-0", "display": "Creatinine [Mass/volume] in Serum or Plasma", "unit": "mg/dL", "category": "laboratory"},
}


class FHIRNormalizer:
    """Normalizes laboratory units and vitals to standard UCUM / LOINC representation."""

    @staticmethod
    def normalize_temperature(val: float, unit: str = "F") -> float:
        """Converts Fahrenheit or Kelvin temperature values to Celsius (UCUM: Cel)."""
        u = unit.strip().upper()
        if u in ("F", "FAHRENHEIT", "[DEGF]", "DEGF"):
            return round((float(val) - 32.0) * 5.0 / 9.0, 1)
        if u in ("K", "KELVIN"):
            return round(float(val) - 273.15, 1)
        return round(float(val), 1)

    @staticmethod
    def normalize_spo2(val: float) -> float:
        """Normalizes SpO2 to percentage [0.0, 100.0] (handles 0-1 fractional inputs)."""
        v = float(val)
        if 0.0 < v <= 1.0:
            v *= 100.0
        return round(max(0.0, min(100.0, v)), 1)

    @staticmethod
    def normalize_lab_value(analyte: str, value: float, unit: str) -> Tuple[float, str]:
        """
        Normalizes common critical-care lab analytes to canonical UCUM units.
        Returns (normalized_value, canonical_unit).
        """
        key = analyte.strip().lower().replace("-", "_").replace(" ", "_")
        u = unit.strip().lower().replace(" ", "")
        v = float(value)

        if key == "wbc":
            # 10^9/L is numerically identical to 10^3/uL
            if u in ("/ul", "cells/ul"):
                return round(v / 1000.0, 2), "10*3/uL"
            return round(v, 2), "10*3/uL"

        if key == "glucose":
            if u in ("mmol/l",):
                return round(v * 18.0182, 1), "mg/dL"
            return round(v, 1), "mg/dL"

        if key == "creatinine":
            if u in ("umol/l", "µmol/l", "mcmol/l"):
                return round(v / 88.4, 2), "mg/dL"
            return round(v, 2), "mg/dL"

        if key == "lactate":
            if u in ("mg/dl",):
                return round(v / 9.008, 2), "mmol/L"
            return round(v, 2), "mmol/L"

        if key == "crp":
            if u in ("mg/dl",):
                return round(v * 10.0, 1), "mg/L"
            return round(v, 1), "mg/L"

        if key in ("d_dimer", "ddimer"):
            if u in ("ug/ml", "µg/ml", "mg/l", "ug/mlfeu", "mg/lfeu"):
                return round(v * 1000.0, 1), "ng/mL"
            return round(v, 1), "ng/mL"

        if key in ("troponin", "troponin_t", "troponin_i"):
            if u in ("ng/l", "pg/ml"):
                return round(v / 1000.0, 4), "ng/mL"
            return round(v, 4), "ng/mL"

        canonical_unit = LOINC_REGISTRY.get(key, {}).get("unit", unit)
        return round(v, 3), canonical_unit

    @classmethod
    def normalize_vitals_dict(cls, raw_vitals: Dict[str, Any]) -> Dict[str, Any]:
        """
        Standardizes heterogeneous vital-sign keys and units into canonical UCUM fields,
        and derives Mean Arterial Pressure (MAP) and Shock Index when possible.
        """
        if not isinstance(raw_vitals, dict):
            return {}

        alias_map = {
            "hr": "heart_rate",
            "heart_rate": "heart_rate",
            "heartrate": "heart_rate",
            "pulse": "heart_rate",
            "rr": "respiratory_rate",
            "resp": "respiratory_rate",
            "resprate": "respiratory_rate",
            "respiratory_rate": "respiratory_rate",
            "spo2": "spo2_percent",
            "spo2_percent": "spo2_percent",
            "o2sat": "spo2_percent",
            "sbp": "blood_pressure_systolic",
            "blood_pressure_systolic": "blood_pressure_systolic",
            "dbp": "blood_pressure_diastolic",
            "blood_pressure_diastolic": "blood_pressure_diastolic",
            "temp_c": "temperature_c",
            "temperature_c": "temperature_c",
            "temp_f": "temperature_f",
            "temperature_f": "temperature_f",
            "temp": "temperature",
            "temperature": "temperature",
            "o2_device": "o2_device",
        }

        normalized: Dict[str, Any] = {}
        for k, v in raw_vitals.items():
            if v is None:
                continue
            canon = alias_map.get(k.lower(), k.lower())
            if canon == "spo2_percent":
                normalized["spo2_percent"] = cls.normalize_spo2(float(v))
            elif canon == "temperature_f":
                normalized["temperature_c"] = cls.normalize_temperature(float(v), "F")
            elif canon == "temperature_c":
                normalized["temperature_c"] = cls.normalize_temperature(float(v), "C")
            elif canon == "temperature":
                val_f = float(v)
                # Heuristic: values > 45 are Fahrenheit
                unit = "F" if val_f > 45.0 else "C"
                normalized["temperature_c"] = cls.normalize_temperature(val_f, unit)
            elif canon in ("heart_rate", "respiratory_rate", "blood_pressure_systolic", "blood_pressure_diastolic"):
                try:
                    normalized[canon] = float(v)
                except (TypeError, ValueError):
                    pass
            else:
                normalized[canon] = v

        sbp = normalized.get("blood_pressure_systolic")
        dbp = normalized.get("blood_pressure_diastolic")
        hr = normalized.get("heart_rate")

        if sbp is not None and dbp is not None:
            normalized["mean_arterial_pressure"] = round((sbp + 2.0 * dbp) / 3.0, 1)
        if hr is not None and sbp is not None and sbp > 0:
            normalized["shock_index"] = round(hr / sbp, 2)

        return normalized

    @staticmethod
    def format_fhir_observation(
        code: str,
        display: str,
        value: Any,
        unit: str,
        patient_id: Optional[str] = None,
        category: str = "vital-signs",
        interpretation: Optional[str] = None,
        effective_datetime: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Creates a standardized FHIR R4 Observation resource."""
        obs: Dict[str, Any] = {
            "resourceType": "Observation",
            "status": "final",
            "category": [{
                "coding": [{
                    "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                    "code": category,
                }]
            }],
            "code": {
                "coding": [{
                    "system": "http://loinc.org",
                    "code": code,
                    "display": display,
                }]
            },
            "effectiveDateTime": effective_datetime or datetime.now(timezone.utc).isoformat(),
            "valueQuantity": {
                "value": value,
                "unit": unit,
                "system": "http://unitsofmeasure.org",
                "code": unit,
            },
        }
        if patient_id:
            obs["subject"] = {"reference": f"Patient/{patient_id}"}
        if interpretation:
            obs["interpretation"] = [{"text": interpretation}]
        return obs

    @classmethod
    def build_vitals_fhir_observations(
        cls,
        raw_vitals: Dict[str, Any],
        patient_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Converts a raw vitals dictionary into a list of normalized FHIR R4 Observation resources."""
        norm = cls.normalize_vitals_dict(raw_vitals)
        observations: List[Dict[str, Any]] = []

        field_to_loinc = {
            "heart_rate": "heart_rate",
            "respiratory_rate": "respiratory_rate",
            "spo2_percent": "spo2",
            "blood_pressure_systolic": "blood_pressure_systolic",
            "blood_pressure_diastolic": "blood_pressure_diastolic",
            "mean_arterial_pressure": "mean_arterial_pressure",
            "temperature_c": "temperature_c",
        }

        for field_key, loinc_key in field_to_loinc.items():
            if field_key in norm and loinc_key in LOINC_REGISTRY:
                meta = LOINC_REGISTRY[loinc_key]
                observations.append(
                    cls.format_fhir_observation(
                        code=meta["code"],
                        display=meta["display"],
                        value=norm[field_key],
                        unit=meta["unit"],
                        patient_id=patient_id,
                        category=meta["category"],
                    )
                )
        return observations
