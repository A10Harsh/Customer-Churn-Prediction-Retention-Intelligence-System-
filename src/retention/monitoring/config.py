"""Validated monitoring policies; no secrets or model settings live here."""

from dataclasses import dataclass
from pathlib import Path

from retention.utils.config import load_config


@dataclass(frozen=True)
class MonitoringConfig:
    policy_version: str
    window_days: int
    min_unique_customers: int
    max_events: int
    numerical_drift_p_value: float
    categorical_drift_p_value: float
    feature_drift_warning_pct: float
    feature_drift_critical_pct: float
    psi_warning: float
    psi_critical: float
    latency_p95_warning_ms: float
    latency_p95_critical_ms: float
    http_5xx_warning_pct: float
    http_5xx_critical_pct: float
    report_dir: Path

    @classmethod
    def load(cls, path: str | Path = "configs/monitoring.yaml"):
        raw = load_config(path)
        result = cls(**{**raw, "report_dir": Path(raw["report_dir"])})
        result.validate()
        return result

    def validate(self):
        if not self.policy_version or self.window_days < 1:
            raise ValueError(
                "Monitoring policy version and positive window are required"
            )
        if not 1 <= self.min_unique_customers <= self.max_events:
            raise ValueError("Monitoring sample limits are invalid")
        for value in (self.numerical_drift_p_value, self.categorical_drift_p_value):
            if not 0 < value < 1:
                raise ValueError("Drift p-value thresholds must be in (0, 1)")
        if (
            not 0
            <= self.feature_drift_warning_pct
            < self.feature_drift_critical_pct
            <= 100
        ):
            raise ValueError("Feature drift severity thresholds are invalid")
        if not 0 < self.psi_warning < self.psi_critical:
            raise ValueError("PSI severity thresholds are invalid")
        if not 0 < self.latency_p95_warning_ms < self.latency_p95_critical_ms:
            raise ValueError("Latency severity thresholds are invalid")
        if not 0 <= self.http_5xx_warning_pct < self.http_5xx_critical_pct <= 100:
            raise ValueError("HTTP error severity thresholds are invalid")
        if self.report_dir.is_absolute() or ".." in self.report_dir.parts:
            raise ValueError("Monitoring report directory must be project-relative")
