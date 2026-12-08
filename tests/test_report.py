from soc_triage.report import build
from soc_triage.train import main

ARGS = ["--data", "synthetic", "--n", "6000"]


def test_report_contains_every_section_and_flags_synthetic(tmp_path):
    a = main(ARGS + ["--out", str(tmp_path / "a")])
    b = main(ARGS + ["--out", str(tmp_path / "b"), "--drop-features", "destination_port"])
    text = build(b, a)  # main run = the one without destination_port
    for section in ("## Setup", "## Headline", "## Recall by attack type", "## Unseen-attack test",
                    "## Ablation"):
        assert section in text
    assert "SYNTHETIC" in text and "Static rule baseline" in text and "n/a" in text
    assert "Without destination_port" in text and "All features" in text and "capped at" in text
    assert text.index("Without destination_port") < text.index("All features")


def test_report_without_ablation_has_no_ablation_section(tmp_path):
    a = main(ARGS + ["--out", str(tmp_path / "a"), "--skip-holdout"])
    text = build(a)
    assert "## Ablation" not in text and "Unseen-attack test not run." in text
