import pytest
from fastapi.testclient import TestClient

from soc_triage import api
from soc_triage.train import main as train_main


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("models")
    report = train_main(["--data", "synthetic", "--n", "6000", "--out", str(out)])
    return out, report


def test_model_beats_rule_baseline(trained):
    _, report = trained
    r = report["results"]
    best = r[report["selected_model"]]
    assert best["pr_auc"] > 0.5
    assert best["recall"] >= 0.85
    # The static rule misses most attacks; the model must catch substantially more of them.
    assert best["recall"] > r["rule_baseline"]["recall"] + 0.3
    assert set(report["per_attack_type_recall"]) == {"scan", "dos", "brute_force", "stealth"}
    assert set(report["leave_one_attack_out"]) == {"scan", "dos", "brute_force", "stealth"}


def test_api_ranks_and_validates(trained, monkeypatch):
    out, _ = trained
    monkeypatch.setenv("SOC_MODEL_PATH", str(out / "triage.joblib"))
    api.get_artifact.cache_clear()
    c = TestClient(api.app)
    assert c.get("/health").json()["model_loaded"] is True

    scan = {"alert_id": "scan", "features": {"syn_flag_count": 1, "ack_flag_count": 0,
            "total_fwd_packets": 1, "total_backward_packets": 0, "init_win_bytes_forward": 1024,
            "destination_port": 51234, "flow_duration": 3000}}
    benign = {"alert_id": "web", "features": {"destination_port": 443, "syn_flag_count": 0,
              "ack_flag_count": 1}}
    res = c.post("/triage", json={"alerts": [benign, scan]}).json()["results"]
    assert [r["rank"] for r in res] == [1, 2]
    assert res[0]["alert_id"] == "scan" and res[0]["score"] > res[1]["score"]
    assert res[0]["reasons"] and res[0]["summary"]

    assert c.post("/triage", json={"alerts": [{"features": {"bogus": 1.0}}]}).status_code == 422
    assert c.post("/triage", json={"alerts": []}).status_code == 422


def test_api_503_without_model(monkeypatch, tmp_path):
    monkeypatch.setenv("SOC_MODEL_PATH", str(tmp_path / "missing.joblib"))
    api.get_artifact.cache_clear()
    assert TestClient(api.app).post(
        "/triage", json={"alerts": [{"features": {"destination_port": 80}}]}).status_code == 503
