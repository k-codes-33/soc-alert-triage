"""Build demo alerts from REAL CIC-IDS2017 rows. Alert ids are neutral (alert-1, ...); the true
labels go in a sibling *_truth.json so the demo does not give the answer away."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import FEATURES, load_cic


def make_samples(raw_dir, out, n_benign: int = 3, n_attack_types: int = 3, seed: int = 7,
                 sample_frac: float = 0.02, min_rows: int = 50) -> dict:
    df = load_cic(raw_dir, sample_frac=sample_frac, attack_rate=0.2, seed=seed)
    counts = df[df["label"] == 1]["attack_type"].value_counts()
    types = sorted(t for t in counts.index if counts[t] >= min_rows)
    if not types:
        raise ValueError(f"No attack type has at least {min_rows} rows in the sample; "
                         "raise --sample-frac (or lower --min-rows).")
    pick = np.random.RandomState(seed).choice(len(types), size=min(n_attack_types, len(types)),
                                              replace=False)
    attacks = pd.concat([df[df["attack_type"] == types[i]].sample(n=1, random_state=seed) for i in pick])
    benign = df[df["label"] == 0].sample(n=n_benign, random_state=seed)
    rows = pd.concat([attacks, benign]).sample(frac=1.0, random_state=seed)

    alerts, truth = [], {}
    for i, (_, r) in enumerate(rows.iterrows(), 1):
        aid = f"alert-{i}"
        alerts.append({"alert_id": aid, "features": {k: round(float(r[k]), 3) for k in FEATURES}})
        truth[aid] = r["attack_type"]
    out = Path(out)
    out.write_text(json.dumps({"alerts": alerts}, indent=2))
    out.with_name(out.stem + "_truth.json").write_text(json.dumps(truth, indent=2))
    return truth


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Create demo alerts from real CIC-IDS2017 rows")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--out", default="examples/sample_alerts_cic.json")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--sample-frac", type=float, default=0.02)
    p.add_argument("--min-rows", type=int, default=50)
    a = p.parse_args(argv)
    truth = make_samples(a.raw_dir, a.out, seed=a.seed, sample_frac=a.sample_frac,
                         min_rows=a.min_rows)
    print(f"wrote {a.out} (+ truth file). Ground truth:")
    for k, v in truth.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
