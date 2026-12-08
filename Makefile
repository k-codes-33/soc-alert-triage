PY ?= python
export PYTHONPATH := src

.PHONY: install train-synth train demo test ablate-port serve samples report pin-serve export-demo
install:
	$(PY) -m pip install -r requirements.txt

train-synth:
	$(PY) -m soc_triage.train --data synthetic

train:
	$(PY) -m soc_triage.train --data cic --raw-dir data/raw --sample-frac 0.1 --attack-rate 0.05

demo:
	@test -f models/triage.joblib || $(MAKE) train-synth
	$(PY) -m uvicorn soc_triage.api:app --port 8000

test:
	$(PY) -m pytest -q

ablate-port:
	$(PY) -m soc_triage.train --data cic --raw-dir data/raw --sample-frac 0.1 --attack-rate 0.05 --drop-features destination_port --out models_ablation
	$(PY) -m soc_triage.compare models/metrics.json models_ablation/metrics.json

serve:
	$(PY) -m uvicorn soc_triage.api:app --port 8000

samples:
	$(PY) -m soc_triage.make_samples --raw-dir data/raw --out examples/sample_alerts_cic.json

report:
	$(PY) -m soc_triage.report models_ablation/metrics.json models/metrics.json --out RESULTS.md

pin-serve:
	$(PY) -m soc_triage.pin_deps

export-demo:
	mkdir -p demo_model
	cp models_ablation/triage.joblib demo_model/triage.joblib
	cp models_ablation/metrics.json demo_model/metrics.json
	ls -lh demo_model
