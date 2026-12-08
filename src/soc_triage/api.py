"""FastAPI service: POST alerts, get them back ranked with reasons and a summary."""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .data import FEATURES
from .explain import top_reasons
from .landing import LANDING_HTML
from .summarize import summarize

app = FastAPI(title="SOC Alert Triage", version="0.1.0")
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def landing():
    return LANDING_HTML


@app.get("/samples")
def samples():
    """Demo alerts (+ optional ground truth). Prefers real CIC rows, falls back to the synthetic file."""
    path = Path(os.environ.get("SOC_SAMPLES_PATH", EXAMPLES / "sample_alerts_cic.json"))
    if not path.exists():
        path = EXAMPLES / "sample_alerts.json"
    truth_path = path.with_name(path.stem + "_truth.json")
    return {"alerts": json.loads(path.read_text())["alerts"], "source": path.name,
            "truth": json.loads(truth_path.read_text()) if truth_path.exists() else {}}


@app.get("/model-info")
def model_info():
    """Headline metrics of the served model, read from the metrics.json saved beside it."""
    path = Path(os.environ.get("SOC_MODEL_PATH", "models/triage.joblib")).with_name("metrics.json")
    repo = os.environ.get("SOC_REPO_URL")
    if not path.exists():
        return {"available": False, "repo_url": repo}
    m = json.loads(path.read_text())
    r = m["results"][m["selected_model"]]
    unseen = [v["recall_unseen"] for v in m.get("leave_one_attack_out", {}).values() if "recall_unseen" in v]
    return {"available": True, "data_source": m["data_source"], "attack_prevalence": m["attack_prevalence"],
            "recall": r["recall"], "precision": r["precision"], "false_positive_rate": r["false_positive_rate"],
            "unseen_recall_avg": sum(unseen) / len(unseen) if unseen else None,
            "dropped_features": m.get("dropped_features", []), "repo_url": repo}


class Alert(BaseModel):
    alert_id: str | None = None
    features: dict[str, float]


class TriageRequest(BaseModel):
    alerts: list[Alert] = Field(min_length=1, max_length=1000)


@lru_cache(maxsize=1)
def get_artifact(path: str) -> dict:
    return joblib.load(path)


def _artifact() -> dict:
    path = os.environ.get("SOC_MODEL_PATH", "models/triage.joblib")
    if not Path(path).exists():
        raise HTTPException(503, f"Model not found at {path}. Run `make train-synth` first.")
    return get_artifact(path)


@app.get("/health")
def health():
    path = os.environ.get("SOC_MODEL_PATH", "models/triage.joblib")
    return {"status": "ok", "model_loaded": Path(path).exists()}


@app.post("/triage")
def triage(req: TriageRequest):
    art = _artifact()
    feats, median, iqr, thr = art["features"], art["median"], art["iqr"], art["threshold"]
    rows, ignored = [], set()
    for i, a in enumerate(req.alerts):
        unknown = set(a.features) - set(FEATURES)  # names outside the schema are errors
        if unknown:
            raise HTTPException(422, f"Alert {i}: unknown features {sorted(unknown)}")
        if any(not math.isfinite(v) for v in a.features.values()):
            raise HTTPException(422, f"Alert {i}: non-finite feature value")
        ignored |= set(a.features) - set(feats)  # valid features this model was trained without
        used = {k: v for k, v in a.features.items() if k in feats}
        rows.append({**median.to_dict(), **used})  # missing features -> benign median
    X = pd.DataFrame(rows)[feats]
    scores = art["model"].predict_proba(X)[:, 1]

    results = []
    for i, (a, s) in enumerate(zip(req.alerts, scores)):
        s = float(s)
        priority = "critical" if s >= 0.9 else "high" if s >= thr else "low"
        reasons = top_reasons(X.iloc[i], median, iqr)
        aid = a.alert_id or str(i)
        results.append({"alert_id": aid, "score": round(s, 4), "priority": priority,
                        "reasons": reasons, "summary": summarize(aid, s, priority, reasons)})
    results.sort(key=lambda r: r["score"], reverse=True)
    for rank, r in enumerate(results, 1):
        r["rank"] = rank
    return {"model": art["model_kind"], "data_source": art["data_source"],
            "ignored_features": sorted(ignored), "results": results}
