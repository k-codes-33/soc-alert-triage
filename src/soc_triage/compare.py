"""Side-by-side comparison of two metrics.json files (e.g. baseline vs a feature ablation)."""
from __future__ import annotations

import json
import sys


def compare(a: dict, b: dict, name_a: str = "baseline", name_b: str = "ablation") -> str:
    lines = [f"{name_a}: model={a['selected_model']}, dropped={a.get('dropped_features') or 'none'}",
             f"{name_b}: model={b['selected_model']}, dropped={b.get('dropped_features') or 'none'}", ""]

    def row(name, x, y):
        lines.append(f"{name:30s}{x:10.3f}{y:10.3f}{y - x:+10.3f}")

    lines.append(f"{'metric':30s}{name_a:>10s}{name_b:>10s}{'change':>10s}")
    ra, rb = a["results"][a["selected_model"]], b["results"][b["selected_model"]]
    for k in ("recall", "precision", "false_positive_rate", "pr_auc"):
        row(k, ra[k], rb[k])

    lines += ["", "Recall by attack type (types with enough test rows in both runs)"]
    for t, v in a["per_attack_type_recall"].items():
        w = b["per_attack_type_recall"].get(t)
        if w and v["reliable"] and w["reliable"]:
            row(t, v["recall"], w["recall"])

    if "leave_one_attack_out" in a and "leave_one_attack_out" in b:
        lines += ["", "Recall on an UNSEEN attack type (hidden from training)"]
        for t, v in a["leave_one_attack_out"].items():
            w = b["leave_one_attack_out"].get(t)
            if "recall_unseen" in v and w and "recall_unseen" in w:
                row(t, v["recall_unseen"], w["recall_unseen"])
    return "\n".join(lines)


def main(argv=None) -> None:
    path_a, path_b = (argv or sys.argv[1:])[:2]
    with open(path_a) as fa, open(path_b) as fb:
        print(compare(json.load(fa), json.load(fb)))


if __name__ == "__main__":
    main()
