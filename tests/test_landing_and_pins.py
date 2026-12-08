import json

from fastapi.testclient import TestClient

from soc_triage import api
from soc_triage.pin_deps import main as pin_main
from soc_triage.train import main as train_main


def _client(monkeypatch, model_path, **env):
    monkeypatch.setenv("SOC_MODEL_PATH", str(model_path))
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    api.get_artifact.cache_clear()
    return TestClient(api.app)


def test_landing_page_and_model_info_and_samples(tmp_path, monkeypatch):
    train_main(["--data", "synthetic", "--n", "6000", "--out", str(tmp_path), "--drop-features",
                "destination_port"])
    samples = tmp_path / "s.json"
    samples.write_text(json.dumps({"alerts": [{"alert_id": "alert-1",
                                               "features": {"syn_flag_count": 1, "ack_flag_count": 0}}]}))
    (tmp_path / "s_truth.json").write_text(json.dumps({"alert-1": "portscan"}))
    c = _client(monkeypatch, tmp_path / "triage.joblib", SOC_SAMPLES_PATH=samples,
                SOC_REPO_URL="https://github.com/example/soc")

    page = c.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "Run triage" in page.text and "innerHTML" not in page.text

    s = c.get("/samples").json()
    assert s["truth"] == {"alert-1": "portscan"} and len(s["alerts"]) == 1

    info = c.get("/model-info").json()
    assert info["available"] and info["data_source"] == "synthetic"
    assert 0 <= info["recall"] <= 1 and info["dropped_features"] == ["destination_port"]
    assert info["repo_url"] == "https://github.com/example/soc"
    assert info["unseen_recall_avg"] is not None

    # the page's own request works end to end
    assert c.post("/triage", json={"alerts": s["alerts"]}).status_code == 200


def test_samples_fall_back_to_bundled_file_and_info_handles_missing_metrics(tmp_path, monkeypatch):
    train_main(["--data", "synthetic", "--n", "6000", "--out", str(tmp_path), "--skip-holdout"])
    (tmp_path / "metrics.json").unlink()
    c = _client(monkeypatch, tmp_path / "triage.joblib", SOC_SAMPLES_PATH=tmp_path / "nope.json")
    assert len(c.get("/samples").json()["alerts"]) > 0
    assert c.get("/model-info").json()["available"] is False


def test_pin_deps_writes_exact_versions(tmp_path):
    out = tmp_path / "req.txt"
    pin_main([str(out)])
    lines = out.read_text().splitlines()
    assert lines[0].startswith("#")
    assert all("==" in line for line in lines[1:]) and any(line.startswith("scikit-learn==") for line in lines)
