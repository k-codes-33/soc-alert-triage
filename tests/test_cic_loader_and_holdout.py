import numpy as np
import pandas as pd

from soc_triage.data import FEATURES, LABEL, balanced_counts, load_cic, make_synthetic
from soc_triage.holdout import leave_one_attack_out
from soc_triage.metrics import per_type_recall

# Raw CIC-IDS2017 headers: leading spaces, odd capitalisation, slashes.
CIC_NAMES = {
    "destination_port": " Destination Port", "flow_duration": " Flow Duration",
    "total_fwd_packets": " Total Fwd Packets", "total_backward_packets": " Total Backward Packets",
    "fwd_packet_length_mean": " Fwd Packet Length Mean", "bwd_packet_length_mean": " Bwd Packet Length Mean",
    "flow_bytes_s": "Flow Bytes/s", "flow_packets_s": " Flow Packets/s", "flow_iat_mean": " Flow IAT Mean",
    "syn_flag_count": " SYN Flag Count", "ack_flag_count": " ACK Flag Count",
    "init_win_bytes_forward": " Init_Win_bytes_forward", "packet_length_variance": " Packet Length Variance",
}
LABELS = {"benign": "BENIGN", "scan": "PortScan", "dos": "DoS Hulk",
          "brute_force": "Web Attack \x96 Brute Force", "stealth": "Bot"}  # \x96 = CIC's Latin-1 dash


def _write_fake_cic(path):
    df = make_synthetic(2000, attack_rate=0.2, seed=3)
    raw = df[FEATURES].rename(columns=CIC_NAMES)
    raw[" Label"] = df["attack_type"].map(LABELS)
    dup = raw.head(40)                       # 40 exact duplicates
    bad = raw.head(1).copy()
    bad["Flow Bytes/s"] = np.inf             # CIC contains inf values
    pd.concat([raw, dup, bad]).to_csv(path, index=False, encoding="latin-1")
    return len(raw)


def test_loader_parses_real_cic_format_and_dedupes(tmp_path):
    n = _write_fake_cic(tmp_path / "Monday.csv")
    df = load_cic(tmp_path, sample_frac=1.0, attack_rate=None)
    assert list(df.columns) == FEATURES + [LABEL, "attack_type"]
    assert len(df) == n   # 40 duplicates removed, the inf row dropped, originals untouched
    assert df.attrs["duplicates_removed"] == 40
    assert not np.isinf(df[FEATURES].to_numpy()).any() and not df.isna().any().any()
    assert "web_attack_brute_force" in set(df["attack_type"])   # label normalised across encodings
    assert (df[LABEL] == (df["attack_type"] != "benign")).all()


def test_balanced_counts_keeps_rare_types_whole():
    out = balanced_counts({"rare": 10, "big1": 1000, "big2": 1000}, 300)
    assert out == {"rare": 10, "big1": 145, "big2": 145}


def test_balanced_sampling_hits_rate_and_evens_out_types(tmp_path):
    _write_fake_cic(tmp_path / "Monday.csv")
    df = load_cic(tmp_path, sample_frac=1.0, attack_rate=0.05, attack_sampling="balanced")
    assert abs(df[LABEL].mean() - 0.05) < 0.01
    counts = df[df[LABEL] == 1]["attack_type"].value_counts()
    assert counts.max() - counts.min() <= 2          # near-equal across types


def test_per_type_recall_flags_small_types():
    types = np.array(["benign"] * 50 + ["a"] * 40 + ["b"] * 5)
    scores = np.array([0.1] * 50 + [0.9] * 40 + [0.9, 0.9, 0.1, 0.1, 0.1])
    r = per_type_recall(types, scores, 0.5, min_n=30)
    assert r["a"]["recall"] == 1.0 and r["a"]["reliable"] is True
    assert abs(r["b"]["recall"] - 0.4) < 1e-9 and r["b"]["reliable"] is False
    assert "benign" not in r


def test_leave_one_attack_out_runs_and_reports_each_type():
    df = make_synthetic(8000, seed=5)
    out = leave_one_attack_out(df, "hgb", seed=5, verbose=False)
    assert set(out) == {"scan", "dos", "brute_force", "stealth"}
    for r in out.values():
        assert 0.0 <= r["recall_unseen"] <= 1.0 and 0.0 <= r["false_positive_rate"] <= 1.0
