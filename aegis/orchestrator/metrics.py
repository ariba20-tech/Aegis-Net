"""
AEGIS-NET Performance & Cyclic Retry Metrics Engine
Owner: Ariba Hurrain Hussain (Orchestration & Integration)

Computes quantitative metrics for research papers and viva presentations:
- Cyclic retry frequency & trigger rate
- Confidence gain on Doctor-Critic retry
- Inter-agent conflict detection & resolution rate
- End-to-end turnaround latency
"""

import time
import json
import os
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class EncounterMetricRecord:
    patient_id: str
    encounter_id: str
    timestamp: str
    total_iterations: int
    retry_triggered: bool
    initial_confidence: float
    final_confidence: float
    confidence_gain: float
    conflicts_detected: int
    triage_assigned: str
    latency_ms: float
    critic_notes: str


class MetricsTracker:
    """Singleton/Central performance recorder for the AEGIS-NET orchestrator."""

    def __init__(self, storage_path: Optional[str] = None):
        self.storage_path = storage_path or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "data", "metrics_history.json"
        )
        self.records: List[EncounterMetricRecord] = []
        self._load()

    def record_run(
        self,
        patient_id: str,
        encounter_id: str,
        iterations: int,
        initial_confidence: float,
        final_confidence: float,
        conflicts_count: int,
        triage: str,
        latency_ms: float,
        critic_notes: str = ""
    ) -> EncounterMetricRecord:
        record = EncounterMetricRecord(
            patient_id=patient_id,
            encounter_id=encounter_id,
            timestamp=datetime.utcnow().isoformat() + "Z",
            total_iterations=iterations,
            retry_triggered=(iterations > 1),
            initial_confidence=round(initial_confidence, 4),
            final_confidence=round(final_confidence, 4),
            confidence_gain=round(final_confidence - initial_confidence, 4),
            conflicts_detected=conflicts_count,
            triage_assigned=triage,
            latency_ms=round(latency_ms, 2),
            critic_notes=critic_notes
        )
        self.records.append(record)
        self._save()
        return record

    def get_summary_statistics(self) -> Dict[str, Any]:
        """Calculates quantitative performance statistics across all evaluated encounters."""
        if not self.records:
            return {
                "total_encounters_evaluated": 0,
                "retry_trigger_rate_pct": 0.0,
                "mean_initial_confidence_pct": 0.0,
                "mean_final_confidence_pct": 0.0,
                "mean_confidence_gain_pct": 0.0,
                "mean_turnaround_latency_ms": 0.0,
                "total_conflicts_surfaced": 0,
                "triage_distribution": {}
            }

        total = len(self.records)
        retries = sum(1 for r in self.records if r.retry_triggered)
        mean_init = sum(r.initial_confidence for r in self.records) / total
        mean_final = sum(r.final_confidence for r in self.records) / total
        mean_gain = sum(r.confidence_gain for r in self.records) / total
        mean_lat = sum(r.latency_ms for r in self.records) / total
        total_conflicts = sum(r.conflicts_detected for r in self.records)

        triage_dist: Dict[str, int] = {}
        for r in self.records:
            triage_dist[r.triage_assigned] = triage_dist.get(r.triage_assigned, 0) + 1

        return {
            "total_encounters_evaluated": total,
            "retry_trigger_rate_pct": round((retries / total) * 100, 1),
            "mean_initial_confidence_pct": round(mean_init * 100, 2),
            "mean_final_confidence_pct": round(mean_final * 100, 2),
            "mean_confidence_gain_pct": round(mean_gain * 100, 2),
            "mean_turnaround_latency_ms": round(mean_lat, 2),
            "total_conflicts_surfaced": total_conflicts,
            "triage_distribution": triage_dist
        }

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
            with open(self.storage_path, "w") as f:
                json.dump([asdict(r) for r in self.records], f, indent=2)
        except Exception:
            pass

    def _load(self):
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, "r") as f:
                    data = json.load(f)
                    self.records = [EncounterMetricRecord(**d) for d in data]
            except Exception:
                self.records = []


# Global metrics tracker instance
global_metrics_tracker = MetricsTracker()
