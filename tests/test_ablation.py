import joblib
import pytest

from soc_triage.compare import compare
from soc_triage.train import main

ARGS = ["--data", "synthetic", "--n", "6000"]


def test_dropped_features_leave_the_model_but_rule_baseline_still_runs(tmp_path):
    rep = main(ARGS + ["--out", str(tmp_path), "--drop-features", "destination_port,syn_flag_count"])
    art = joblib.load(tmp_path / "triage.joblib")
    assert "destination_port" not in art["features"] and "syn_flag_count" not in art["features"]
    assert rep["dropped_features"] == ["destination_port", "syn_flag_count"]
    assert "rule_baseline" in rep["results"]  # rule needs syn_flag_count: uses the full frame


def test_unknown_feature_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        main(ARGS + ["--out", str(tmp_path), "--drop-features", "not_a_feature"])


def test_compare_reports_all_three_sections(tmp_path):
    a = main(ARGS + ["--out", str(tmp_path / "a")])
    b = main(ARGS + ["--out", str(tmp_path / "b"), "--drop-features", "destination_port"])
    text = compare(a, b)
    assert "false_positive_rate" in text and "Recall by attack type" in text and "UNSEEN" in text
    assert "dropped=['destination_port']" in text
