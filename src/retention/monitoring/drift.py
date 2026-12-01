"""Explicit Evidently tests and independent PSI distances."""

import math

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift

from retention.database.validation import CATEGORIES, COLUMNS, NUMERIC
from retention.monitoring.psi import population_stability_index, psi_severity


def calculate_drift(reference: pd.DataFrame, current: pd.DataFrame, config):
    definitions = DataDefinition(
        numerical_columns=list(NUMERIC), categorical_columns=list(CATEGORIES)
    )
    results = []
    metrics = []
    tested = []
    for name in COLUMNS:
        numeric = name in NUMERIC
        ref, cur = reference[name], current[name]
        untestable = (
            ref.nunique(dropna=True) < 2 or ref.isna().any() or cur.isna().any()
        )
        if not numeric and not set(cur.astype(str)).issubset(set(ref.astype(str))):
            untestable = True
        method = "ks" if numeric else "chisquare"
        threshold = (
            config.numerical_drift_p_value
            if numeric
            else config.categorical_drift_p_value
        )
        psi = population_stability_index(ref, cur, numeric=numeric)
        item = {
            "feature": name,
            "method": method,
            "score": None,
            "threshold": threshold,
            "drifted": None,
            "psi": psi,
            "psi_severity": psi_severity(psi, config.psi_warning, config.psi_critical),
            "reference_missing_pct": float(ref.isna().mean() * 100),
            "current_missing_pct": float(cur.isna().mean() * 100),
        }
        results.append(item)
        if not untestable:
            metrics.append(ValueDrift(column=name, method=method, threshold=threshold))
            tested.append(item)
    snapshot = None
    if metrics:
        snapshot = Report(metrics=metrics).run(
            Dataset.from_pandas(
                current.loc[:, list(COLUMNS)], data_definition=definitions
            ),
            Dataset.from_pandas(
                reference.loc[:, list(COLUMNS)], data_definition=definitions
            ),
        )
        for item, metric in zip(tested, snapshot.dict()["metrics"], strict=True):
            value = float(metric["value"])
            if math.isfinite(value):
                item["score"] = value
                item["drifted"] = value < item["threshold"]
    eligible = sum(item["drifted"] is not None for item in results)
    drifted = sum(item["drifted"] is True for item in results)
    return (
        results,
        {
            "eligible_features": eligible,
            "untested_features": len(COLUMNS) - eligible,
            "drifted_features": drifted,
            "drifted_feature_pct": 100 * drifted / eligible if eligible else None,
        },
        snapshot,
    )
