"""Population stability index with fixed reference bins and finite smoothing."""

import numpy as np
import pandas as pd


def population_stability_index(
    reference, current, *, numeric: bool, bins: int = 10, epsilon: float = 1e-6
) -> float | None:
    ref = pd.Series(reference).dropna()
    cur = pd.Series(current).dropna()
    if ref.empty or cur.empty:
        return None
    if numeric:
        ref = pd.to_numeric(ref, errors="coerce").dropna().to_numpy(dtype=float)
        cur = pd.to_numeric(cur, errors="coerce").dropna().to_numpy(dtype=float)
        ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
        if not len(ref) or not len(cur):
            return None
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        if len(edges) < 2:
            edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
        edges[0], edges[-1] = -np.inf, np.inf
        ref_counts = np.histogram(ref, bins=edges)[0]
        cur_counts = np.histogram(cur, bins=edges)[0]
    else:
        categories = sorted(set(ref.astype(str)) | set(cur.astype(str)))
        ref_counts = (
            ref.astype(str).value_counts().reindex(categories, fill_value=0).to_numpy()
        )
        cur_counts = (
            cur.astype(str).value_counts().reindex(categories, fill_value=0).to_numpy()
        )
    a = (ref_counts + epsilon) / (ref_counts.sum() + epsilon * len(ref_counts))
    b = (cur_counts + epsilon) / (cur_counts.sum() + epsilon * len(cur_counts))
    return float(np.sum((b - a) * np.log(b / a)))


def psi_severity(value, warning: float, critical: float):
    if value is None:
        return "UNTESTED"
    if value > critical:
        return "CRITICAL"
    if value >= warning:
        return "WARNING"
    return "HEALTHY"
