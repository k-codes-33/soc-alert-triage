"""Train + evaluate. Threshold is chosen on a validation split, then reported on a held-out test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split

from .data import FEATURES, LABEL, load_cic, make_synthetic
from .holdout import leave_one_attack_out
from .metrics import at_threshold, evaluate, per_type_recall, threshold_for_recall
from .model import build_model, rule_baseline


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Train SOC alert triage model")
    p.add_argument("--data", choices=["synthetic", "cic"], default="synthetic")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--sample-frac", type=float, default=0.1)
    p.add_argument("--attack-rate", type=float, default=0.05)
    p.add_argument("--attack-sampling", choices=["balanced", "uniform"], default="balanced")
    p.add_argument("--no-dedupe", action="store_true", help="keep exact duplicate rows (not advised)")
    p.add_argument("--drop-features", default="",
                   help="comma-separated features to exclude, for ablation (e.g. destination_port)")
    p.add_argument("--skip-holdout", action="store_true", help="skip the unseen-attack evaluation")
    p.add_argument("--n", type=int, default=20000, help="rows for synthetic data")
    p.add_argument("--target-recall", type=float, default=0.95)
    p.add_argument("--out", default="models")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args(argv)

    df = (make_synthetic(a.n, seed=a.seed) if a.data == "synthetic"
          else load_cic(a.raw_dir, a.sample_frac, a.attack_rate, a.seed,
                        dedupe=not a.no_dedupe, attack_sampling=a.attack_sampling))
    drop = [f.strip() for f in a.drop_features.split(",") if f.strip()]
    if set(drop) - set(FEATURES):
        p.error(f"unknown features to drop: {sorted(set(drop) - set(FEATURES))}")
    features = [f for f in FEATURES if f not in drop]
    X, y, t = df[features], df[LABEL].to_numpy(), df["attack_type"].to_numpy()
    X_tr, X_tmp, y_tr, y_tmp, t_tr, t_tmp = train_test_split(
        X, y, t, test_size=0.4, stratify=y, random_state=a.seed)
    X_val, X_te, y_val, y_te, t_val, t_te = train_test_split(
        X_tmp, y_tmp, t_tmp, test_size=0.5, stratify=y_tmp, random_state=a.seed)

    fitted, results = {}, {}
    for kind in ("logreg", "hgb"):
        m = build_model(kind, a.seed).fit(X_tr, y_tr)
        s_val, s_te = m.predict_proba(X_val)[:, 1], m.predict_proba(X_te)[:, 1]
        thr = threshold_for_recall(y_val, s_val, a.target_recall)
        results[kind] = evaluate(y_te, s_te, thr)
        results[kind]["val_pr_auc"] = evaluate(y_val, s_val, thr)["pr_auc"]
        fitted[kind] = (m, thr, s_te)

    rule_pred = rule_baseline(df.loc[X_te.index])  # rule uses the full frame
    results["rule_baseline"] = at_threshold(y_te, rule_pred, 1)

    best = max(("logreg", "hgb"), key=lambda k: results[k]["val_pr_auc"])  # select on val, not test
    model, thr, _ = fitted[best]
    ben = X_tr[y_tr == 0]
    iqr = (ben.quantile(0.75) - ben.quantile(0.25)).replace(0, 1.0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": thr, "features": features, "median": ben.median(),
                 "iqr": iqr, "model_kind": best, "data_source": a.data}, out / "triage.joblib")

    _, _, s_best = fitted[best]
    report = {"data_source": a.data, "target_recall": a.target_recall, "selected_model": best,
              "attack_prevalence": float(y.mean()), "n_rows": int(len(df)),
              "dropped_features": drop,
              "duplicates_removed": int(df.attrs.get("duplicates_removed", 0)),
              "attack_sampling": a.attack_sampling if a.data == "cic" else "n/a",
              "results": results,
              "per_attack_type_recall": per_type_recall(t_te, s_best, thr)}
    if not a.skip_holdout:
        print("Unseen-attack evaluation (leave-one-attack-type-out):")
        report["leave_one_attack_out"] = leave_one_attack_out(df, best, a.seed, a.target_recall,
                                                            features=features)
    if a.data == "synthetic":
        report["WARNING"] = "Synthetic data: these numbers are NOT real results. Do not quote them."
    (out / "metrics.json").write_text(json.dumps(report, indent=2))

    plt.figure(figsize=(5, 4))
    for kind, (_, _, s_te) in fitted.items():
        pr, rc, _ = precision_recall_curve(y_te, s_te)
        plt.plot(rc, pr, label=f"{kind} (AP={results[kind]['pr_auc']:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(); plt.title(f"PR curve ({a.data})")
    plt.tight_layout(); plt.savefig(out / "pr_curve.png", dpi=120); plt.close()

    print(f"selected={best}  data={a.data}  prevalence={y.mean():.3f}  rows={len(df)}  "
          f"duplicates_removed={report['duplicates_removed']}")
    for k, r in results.items():
        print(f"{k:14s} recall={r['recall']:.3f} precision={r['precision']:.3f} "
              f"workload_reduction={r['workload_reduction']:.3f}")
    print("Recall by attack type (selected model, test split):")
    for name, r in report["per_attack_type_recall"].items():
        flag = "" if r["reliable"] else "  (too few rows - unreliable)"
        print(f"  {name:28s} n={r['n']:5d}  recall={r['recall']:.3f}{flag}")
    return report


if __name__ == "__main__":
    main()
