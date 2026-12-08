import numpy as np

from soc_triage.data import FEATURES, LABEL, make_synthetic, normalize_columns
from soc_triage.metrics import at_threshold, threshold_for_recall


def test_synthetic_schema_and_prevalence():
    df = make_synthetic(5000, attack_rate=0.1, seed=1)
    assert list(df.columns) == FEATURES + [LABEL, "attack_type"]
    assert set(df["attack_type"]) == {"benign", "scan", "dos", "brute_force", "stealth"}
    assert abs(df[LABEL].mean() - 0.1) < 0.01
    assert not df.isna().any().any()


def test_normalize_matches_cic_names():
    import pandas as pd
    cols = [" Flow Bytes/s", "Init_Win_bytes_forward", " Label", "Flow IAT Mean"]
    out = normalize_columns(pd.DataFrame(columns=cols)).columns.tolist()
    assert out == ["flow_bytes_s", "init_win_bytes_forward", "label", "flow_iat_mean"]


def test_threshold_and_workload_perfect_scores():
    y = np.array([0] * 90 + [1] * 10)
    thr = threshold_for_recall(y, y.astype(float), 0.95)
    r = at_threshold(y, y.astype(float), thr)
    assert r["recall"] == 1.0 and r["precision"] == 1.0
    assert abs(r["workload_reduction"] - 0.9) < 1e-9


def test_threshold_hits_target_recall():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.1, 5000)
    s = y * 0.5 + rng.random(5000) * 0.8
    thr = threshold_for_recall(y, s, 0.95)
    assert at_threshold(y, s, thr)["recall"] >= 0.95
