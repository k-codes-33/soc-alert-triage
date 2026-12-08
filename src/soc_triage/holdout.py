"""Leave-one-attack-type-out evaluation: how well does the model catch an attack family it
has NEVER seen in training? This is the honest test for 'will it work on new attacks?'."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from .data import FEATURES, LABEL
from .metrics import threshold_for_recall
from .model import build_model


def leave_one_attack_out(df: pd.DataFrame, kind: str = "hgb", seed: int = 7,
                         target_recall: float = 0.95, min_n: int = 50, verbose: bool = True,
                         features: list[str] | None = None) -> dict:
    """For each attack type T with >= min_n rows: train on benign + every OTHER attack type,
    pick the threshold on validation data containing only the SEEN attacks (same target recall
    as the main evaluation), then measure recall on T and the false-positive rate on held-out
    benign traffic. Precision is not reported: prevalence differs from the main test set."""
    features = features or FEATURES
    benign = df[df[LABEL] == 0]
    attacks = df[df[LABEL] == 1]
    b_tr, b_tmp = train_test_split(benign, test_size=0.4, random_state=seed)
    b_val, b_te = train_test_split(b_tmp, test_size=0.5, random_state=seed)

    out = {}
    for t, n in attacks["attack_type"].value_counts().items():
        if n < min_n:
            out[t] = {"n": int(n), "skipped": f"fewer than {min_n} rows"}
            continue
        seen, unseen = attacks[attacks["attack_type"] != t], attacks[attacks["attack_type"] == t]
        s_tr, s_val = train_test_split(seen, test_size=0.25, random_state=seed)
        train, val = pd.concat([b_tr, s_tr]), pd.concat([b_val, s_val])
        model = build_model(kind, seed).fit(train[features], train[LABEL])
        thr = threshold_for_recall(val[LABEL], model.predict_proba(val[features])[:, 1], target_recall)
        recall_unseen = float((model.predict_proba(unseen[features])[:, 1] >= thr).mean())
        fpr = float((model.predict_proba(b_te[features])[:, 1] >= thr).mean())
        out[t] = {"n": int(n), "recall_unseen": recall_unseen, "false_positive_rate": fpr}
        if verbose:
            print(f"  held out {t:28s} n={n:6d}  recall on unseen={recall_unseen:.3f}  fpr={fpr:.3f}",
                  flush=True)
    return out
