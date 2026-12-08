"""Analyst-facing summaries. Works offline (template). Optional LLM mode via env vars.

Security note: only feature NAMES and NUMBERS are sent to the LLM, never raw payloads or
free-text fields, so attacker-controlled strings cannot inject instructions into the prompt.
"""
from __future__ import annotations

import os


def template_summary(alert_id, score: float, priority: str, reasons: list[dict]) -> str:
    sig = "; ".join(f"{r['feature']} is {r['deviation_iqr']}x IQR {r['direction']} the benign norm"
                    for r in reasons)
    return f"Alert {alert_id}: {priority} priority (score {score:.2f}). Key signals: {sig}."


def summarize(alert_id, score: float, priority: str, reasons: list[dict]) -> str:
    base = template_summary(alert_id, score, priority, reasons)
    if os.environ.get("SOC_USE_LLM") != "1" or not os.environ.get("ANTHROPIC_API_KEY"):
        return base
    try:
        import anthropic

        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=os.environ.get("SOC_LLM_MODEL", "claude-sonnet-5-5"),
            max_tokens=200,
            messages=[{"role": "user", "content":
                       "Write a 2-sentence triage note for a SOC analyst. Use only these facts and "
                       f"do not speculate beyond them.\n{base}"}],
        )
        return msg.content[0].text.strip()
    except Exception:
        return base  # always degrade gracefully to the offline summary
