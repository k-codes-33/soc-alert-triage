from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def build_model(kind: str = "hgb", seed: int = 7) -> Pipeline:
    log = FunctionTransformer(signed_log1p, feature_names_out="one-to-one")
    if kind == "logreg":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        return Pipeline([("log", log), ("scale", StandardScaler()), ("clf", clf)])
    if kind == "hgb":
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                             class_weight="balanced", random_state=seed)
        return Pipeline([("log", log), ("clf", clf)])
    raise ValueError(f"unknown model kind: {kind}")


def rule_baseline(df) -> np.ndarray:
    """What a naive static rule would do: SYN without ACK, or very high packet rate."""
    return (((df["syn_flag_count"] >= 1) & (df["ack_flag_count"] == 0))
            | (df["flow_packets_s"] > 2000)).astype(int).to_numpy()
