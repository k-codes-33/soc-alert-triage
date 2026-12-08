# SOC Alert Triage

ML-based triage for network-security alerts. Security teams receive far more alerts than they can
investigate, and most are false positives. This service scores each alert, ranks the queue, explains
why, and writes an analyst-ready summary, so analysts spend time on the alerts most likely to be real.

**Headline metric:** share of analyst workload saved *at a fixed detection rate* (default: 95% recall).

## Quick start
```bash
docker compose up --build     # serves the bundled demo model; open http://localhost:8000
# or without Docker:
make install && make demo     # first trains a SYNTHETIC model (pipeline check only), serves on :8000
```
The page at `/` ranks six real CIC-IDS2017 flows and lets you reveal their true labels. The Docker
image and live demo ship a model trained on real CIC-IDS2017 data (without `destination_port`; see
RESULTS.md). `make demo` trains on synthetic data, which is **not** a performance claim.

## Deploying the live demo (Render, free tier)
1. `make pin-serve && make export-demo`, then commit `requirements-serve.txt` and `demo_model/`.
   (The model is a pickle, so the pinned library versions must match the ones that trained it, and
   the `PYTHON_VERSION` in the Dockerfile must match your venv's Python.)
2. Render dashboard: New > Web Service > connect this repo > Language: Docker > Instance type: Free.
3. Open the `onrender.com` URL. The free tier sleeps after 15 idle minutes, so the first visit
   after a pause can take up to about a minute.
4. Optional: set the environment variable `SOC_REPO_URL` to show a source link on the page.

## Serving the real-data model
```bash
make samples                                              # demo alerts built from real CIC rows
SOC_MODEL_PATH=models_ablation/triage.joblib make serve   # the model trained without destination_port
curl -X POST localhost:8000/triage -H 'content-type: application/json' -d @examples/sample_alerts_cic.json
```
The API accepts any feature in the schema and reports the ones the model ignores in
`ignored_features`; names outside the schema return 422. True labels for the demo alerts are in
`examples/sample_alerts_cic_truth.json`.

## Getting the data (real results)
1. Download CIC-IDS2017 "MachineLearningCVE" CSVs from the Canadian Institute for Cybersecurity
   (University of New Brunswick) and place them in `data/raw/`. Do not commit them.
2. `make train`. What it does to the data, and why:
   - **Removes exact duplicate rows** (CIC-IDS2017 has many; copies landing in both train and test
     inflate scores). The count removed is printed and saved in `metrics.json`.
   - Keeps 10% of benign rows and **all** attack rows, then reduces attacks to **5% prevalence**
     (real alert streams are mostly benign). Attacks are sampled **evenly across attack types**
     (`--attack-sampling balanced`, default) so three huge, easy classes (DoS, DDoS, PortScan)
     cannot dominate the headline numbers. Use `--attack-sampling uniform` for CIC's natural mix.
   - Tune with `--sample-frac`, `--attack-rate`; `--skip-holdout` skips the slower unseen-attack test.
3. Results are written to `models/metrics.json` and `models/pr_curve.png`.

## How it works
`alerts (flow features)` -> signed-log transform -> classifier (logistic regression vs gradient
boosting; best chosen on a **validation** split) -> score -> priority (critical / high / low)
+ per-alert reasons (largest deviations from benign traffic, in IQR units) + summary.

- Threshold is set on the validation split to hit the target recall, then reported on a held-out
  test split (no tuning on test data).
- Summaries are templated offline. Optional LLM mode: `pip install -r requirements-llm.txt`,
  set `SOC_USE_LLM=1` and `ANTHROPIC_API_KEY`. It falls back to the template on any failure.

## Results
Generated from real CIC-IDS2017 runs by `make report`. See **[RESULTS.md](RESULTS.md)** for the
headline table, recall by attack type, the unseen-attack test and the `destination_port` ablation.
Numbers are never typed by hand: they come straight from `models/metrics.json`.

## Ablation: does the model lean on `destination_port`?
`make ablate-port` retrains without that feature (same data, seed and split) and prints a
side-by-side comparison with the baseline. A model that keys on port numbers can look strong on
this lab network yet fail elsewhere, so the unseen-attack columns matter most here.

Results are in [RESULTS.md](RESULTS.md).

## Threat model
- **Evasion:** attackers shape traffic to look benign. Mitigation (planned): adversarial testing.
- **Prompt injection:** the LLM sees only feature names and numbers, never raw payloads or text fields.
- **Untrusted input:** API rejects unknown or non-finite features, caps batch size (1000).
- **Model failure:** missed attacks are the costly error, hence recall-first thresholding.

## Known limitations (be upfront about these)
- Exact duplicates are removed, but a random split can still put near-identical flows from the
  same attack session in both train and test. A time-aware split is a stronger evaluation.
- A supervised classifier learns the attacks it was shown. The unseen-attack table quantifies
  how much worse it does on new attack families; an anomaly-detection component is the usual remedy.
- Scores are not calibrated probabilities (training uses class weights), so use them for ranking.
  The "critical" tier is a fixed 0.9 cutoff; deriving tiers from validation data is a planned fix.
- Attack types are sampled evenly, so headline precision depends on that choice and on the 5%
  prevalence assumption (both set by flags, both stated above).
- CIC-IDS2017 is a lab dataset; production traffic differs (distribution shift).
- Reasons are a simple IQR heuristic, not SHAP or causal attribution.
- Threshold chosen on a finite validation set is noisy; add bootstrap confidence intervals.

## Roadmap
by-day split, SHAP explanations, drift monitoring, adversarial-evasion test suite, analyst-feedback loop.

## Dev
`make test` runs the test suite (CI runs it plus a Docker build on every push).
