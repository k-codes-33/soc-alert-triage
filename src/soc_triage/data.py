"""Data loading. Same feature schema for real CIC-IDS2017 CSVs and the synthetic demo set."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "destination_port", "flow_duration", "total_fwd_packets", "total_backward_packets",
    "fwd_packet_length_mean", "bwd_packet_length_mean", "flow_bytes_s", "flow_packets_s",
    "flow_iat_mean", "syn_flag_count", "ack_flag_count", "init_win_bytes_forward",
    "packet_length_variance",
]
LABEL = "label"


def _norm(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", name.strip().lower()).strip("_")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [_norm(c) for c in df.columns]
    return df


def balanced_counts(counts: dict, total: int) -> dict:
    """Split `total` as evenly as possible across types; a type smaller than its share keeps
    all its rows and the leftover is redistributed to the larger types."""
    remaining, out = total, {}
    types = sorted(counts, key=counts.get)  # smallest first
    for i, t in enumerate(types):
        share = remaining // (len(types) - i)
        out[t] = min(counts[t], share)
        remaining -= out[t]
    return out


def load_cic(raw_dir: str | Path, sample_frac: float = 0.1, attack_rate: float | None = 0.05,
             seed: int = 7, dedupe: bool = True, attack_sampling: str = "balanced") -> pd.DataFrame:
    """Load CIC-IDS2017 'MachineLearningCVE' CSVs from raw_dir.

    dedupe: drop exact duplicate rows (CIC-IDS2017 has many; they leak across train/test).
    sample_frac: fraction of BENIGN rows kept. All attack rows are read, then reduced below.
    attack_rate: attack share of the final set. Real alert streams are mostly benign.
    attack_sampling: "balanced" spreads the attack quota evenly across attack TYPES (rare types
        are kept whole), so three huge, easy classes (DoS/DDoS/PortScan) cannot dominate the
        metrics. "uniform" samples attacks at random, which keeps CIC's natural type mix.
    Returns FEATURES + [label, attack_type]; df.attrs['duplicates_removed'] records dedupe count.
    """
    files = sorted(Path(raw_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {raw_dir}. See README: 'Getting the data'.")
    keep = set(FEATURES + [LABEL])
    parts, removed = [], 0
    for f in files:
        df = pd.read_csv(f, usecols=lambda c: _norm(c) in keep, encoding="latin-1", low_memory=False)
        df = normalize_columns(df).replace([np.inf, -np.inf], np.nan).dropna()
        df["attack_type"] = df[LABEL].astype(str).map(_norm)  # e.g. 'dos_hulk', 'benign'
        df[LABEL] = (df["attack_type"] != "benign").astype(int)
        if dedupe:
            before = len(df)
            df = df.drop_duplicates(subset=FEATURES + [LABEL])
            removed += before - len(df)
        ben = df[df[LABEL] == 0].sample(frac=sample_frac, random_state=seed)
        parts.extend([ben, df[df[LABEL] == 1]])
    df = pd.concat(parts, ignore_index=True)
    if dedupe:  # duplicates that span files
        before = len(df)
        df = df.drop_duplicates(subset=FEATURES + [LABEL])
        removed += before - len(df)

    ben, att = df[df[LABEL] == 0], df[df[LABEL] == 1]
    if attack_rate is not None:
        n_att = min(len(att), int(len(ben) * attack_rate / (1 - attack_rate)))
        if attack_sampling == "balanced":
            quota = balanced_counts(att["attack_type"].value_counts().to_dict(), n_att)
            att = pd.concat([g.sample(n=quota[t], random_state=seed)
                             for t, g in att.groupby("attack_type") if quota[t] > 0])
        elif attack_sampling == "uniform":
            att = att.sample(n=n_att, random_state=seed)
        else:
            raise ValueError("attack_sampling must be 'balanced' or 'uniform'")
    out = pd.concat([ben, att], ignore_index=True)
    out = out[FEATURES + [LABEL, "attack_type"]].sample(frac=1.0, random_state=seed)
    out = out.reset_index(drop=True)
    out.attrs["duplicates_removed"] = removed
    return out


def make_synthetic(n: int = 20000, attack_rate: float = 0.08, seed: int = 7) -> pd.DataFrame:
    """SYNTHETIC flows for demos/tests only. Metrics on this data are NOT real results."""
    rng = np.random.default_rng(seed)
    n_att = int(n * attack_rate)
    n_ben = n - n_att

    def benign(k: int) -> pd.DataFrame:
        return pd.DataFrame({
            "destination_port": rng.choice([80, 443, 53, 123, 8080, 22, 3389, 445], size=k,
                                           p=[.25, .4, .15, .05, .05, .04, .03, .03]),
            "flow_duration": rng.lognormal(11, 2.0, k),
            "total_fwd_packets": rng.poisson(8, k) + 1,
            "total_backward_packets": rng.poisson(8, k) + 1,
            "fwd_packet_length_mean": rng.gamma(2, 80, k),
            "bwd_packet_length_mean": rng.gamma(2, 150, k),
            "flow_bytes_s": rng.lognormal(8, 2, k),
            "flow_packets_s": rng.lognormal(3, 1.5, k),
            "flow_iat_mean": rng.lognormal(10, 2, k),
            "syn_flag_count": rng.binomial(1, .3, k),
            "ack_flag_count": rng.binomial(1, .7, k),
            "init_win_bytes_forward": rng.choice([229, 8192, 29200, 65535, -1], size=k,
                                                 p=[.2, .2, .3, .25, .05]),
            "packet_length_variance": rng.lognormal(9, 2, k),
        })

    def scan(k: int) -> pd.DataFrame:
        d = benign(k)
        d["destination_port"] = rng.integers(1, 65535, k)
        d["flow_duration"] = rng.lognormal(8, 1.5, k)
        d["total_fwd_packets"] = rng.integers(1, 4, k)
        d["total_backward_packets"] = rng.integers(0, 2, k)
        d["syn_flag_count"], d["ack_flag_count"] = 1, 0
        d["init_win_bytes_forward"] = 1024
        return d

    def dos(k: int) -> pd.DataFrame:
        d = benign(k)
        d["destination_port"] = rng.choice([80, 443], size=k)
        d["total_fwd_packets"] = rng.poisson(60, k) + 1
        d["flow_packets_s"] = rng.lognormal(6, 1, k)
        d["fwd_packet_length_mean"] = rng.gamma(2, 200, k)
        return d

    def brute(k: int) -> pd.DataFrame:
        d = benign(k)
        d["destination_port"] = rng.choice([22, 21, 3389], size=k)
        d["total_fwd_packets"] = rng.poisson(12, k) + 1
        d["flow_duration"] = rng.lognormal(12, 1, k)
        d["packet_length_variance"] = rng.lognormal(5, 1, k)
        return d

    def stealth(k: int) -> pd.DataFrame:
        """Low-and-slow attacks: mostly benign-looking, but with mild, overlapping shifts."""
        d = benign(k)
        d["flow_packets_s"] = rng.lognormal(4.2, 1.2, k)
        d["total_fwd_packets"] = d["total_fwd_packets"] + rng.poisson(6, k)
        d["syn_flag_count"] = rng.binomial(1, .8, k)
        d["init_win_bytes_forward"] = rng.choice([229, 1024, 8192, 29200], size=k)
        return d

    n_stealth = int(n_att * 0.15)  # keeps the task non-trivial (imperfect separability)
    k = n_att - n_stealth
    attacks = pd.concat([scan(k // 3).assign(attack_type="scan"),
                         dos(k // 3).assign(attack_type="dos"),
                         brute(k - 2 * (k // 3)).assign(attack_type="brute_force"),
                         stealth(n_stealth).assign(attack_type="stealth")])
    df = pd.concat([benign(n_ben).assign(label=0, attack_type="benign"), attacks.assign(label=1)],
                   ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)[FEATURES + [LABEL, "attack_type"]]
