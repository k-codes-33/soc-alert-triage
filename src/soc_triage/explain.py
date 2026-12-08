from __future__ import annotations

import pandas as pd


def top_reasons(row: pd.Series, median: pd.Series, iqr: pd.Series, k: int = 3) -> list[dict]:
    """Per-alert reasons: features deviating most from the benign median, in IQR units.
    A simple, transparent heuristic (not SHAP); documented as such in the README."""
    z = (row - median) / iqr
    out = []
    for f in z.abs().sort_values(ascending=False).head(k).index:
        out.append({"feature": f, "value": float(row[f]),
                    "deviation_iqr": round(float(abs(z[f])), 1),
                    "direction": "above" if z[f] > 0 else "below"})
    return out
