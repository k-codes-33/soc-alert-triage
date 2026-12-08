import json

from fastapi.testclient import TestClient
from test_cic_loader_and_holdout import _write_fake_cic

from soc_triage import api
from soc_triage.make_samples import make_samples
from soc_triage.train import main as train_main

ALERT = {"alert_id": "a", "features": {"destination_port": 22, "syn_flag_count": 1,
                                       "ack_flag_count": 0, "total_fwd_packets": 2}}


def _client(monkeypatch, path):
    monkeypatch.setenv("SOC_MODEL_PATH", str(path))
    api.get_artifact.cache_clear()
    return TestClient(api.app)


def test_api_ignores_valid_features_the_model_was_trained_without(tmp_path, monkeypatch):
    train_main(["--data", "synthetic", "--n", "6000", "--out", str(tmp_path),
                "--drop-features", "destination_port", "--skip-holdout"])
    c = _client(monkeypatch, tmp_path / "triage.joblib")
    r = c.post("/triage", json={"alerts": [ALERT]})
    assert r.status_code == 200
    assert r.json()["ignored_features"] == ["destination_port"]
    assert all(x["feature"] != "destination_port" for x in r.json()["results"][0]["reasons"])
    # names outside the schema are still rejected
    assert c.post("/triage", json={"alerts": [{"features": {"bogus": 1.0}}]}).status_code == 422


def test_full_model_reports_nothing_ignored(tmp_path, monkeypatch):
    train_main(["--data", "synthetic", "--n", "6000", "--out", str(tmp_path), "--skip-holdout"])
    c = _client(monkeypatch, tmp_path / "triage.joblib")
    assert c.post("/triage", json={"alerts": [ALERT]}).json()["ignored_features"] == []


def test_make_samples_from_cic_format_files(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_fake_cic(raw / "Monday.csv")
    out = tmp_path / "s.json"
    truth = make_samples(raw, out, n_benign=2, n_attack_types=2, sample_frac=1.0)
    alerts = json.loads(out.read_text())["alerts"]
    assert len(alerts) == 4 and set(truth) == {a["alert_id"] for a in alerts}
    assert sum(v == "benign" for v in truth.values()) == 2
    assert json.loads(out.with_name("s_truth.json").read_text()) == truth


def test_make_samples_explains_itself_when_data_is_too_small(tmp_path):
    import pytest
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_fake_cic(raw / "Monday.csv")
    with pytest.raises(ValueError, match="raise --sample-frac"):
        make_samples(raw, tmp_path / "s.json", sample_frac=0.02)
