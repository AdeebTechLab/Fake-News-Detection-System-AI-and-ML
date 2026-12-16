"""Optional transformer second opinion + CrewAI together-flow tests.

No weights, torch or CrewAI are needed: the scorer and crew runner
are injected fakes, exactly like production graceful degradation.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import create_app  # noqa: E402
from src.deep_check import AGENT_NAMES, build_context, run_deep_check  # noqa: E402
from src.transformer_inference import (predict_transformer,  # noqa: E402
                                       transformer_status)

TEXT = ("The finance minister told parliament on Monday that the budget "
        "deficit narrowed during the last quarter, according to official "
        "figures released by the statistics bureau.")
ML = {"verdict": "Real News", "leaning": "REAL", "confidence_percent": 88.0,
      "language": {"code": "en", "name": "English"}}
EVIDENCE = {
    "state": "supported", "headline": "Supported", "summary": "Two outlets.",
    "trusted_matches": [
        {"source": "Dawn", "title": "Deficit narrows",
         "url": "https://www.dawn.com/news/123", "published": "today",
         "snippet": "Deficit narrowed."},
        {"source": "Geo News", "title": "Deficit falls",
         "url": "https://www.geo.tv/latest/456", "published": "today",
         "snippet": "Figures released."}],
    "factcheck_matches": [],
}


def test_status_honest_without_trained_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("SIGNALLENS_TRANSFORMER_DIR", str(tmp_path / "none"))
    status = transformer_status()
    assert status["available"] is False
    assert status["model_files_present"] is False
    assert "TF-IDF" in status["role"]


def test_predict_unavailable_never_fakes_score(monkeypatch, tmp_path):
    monkeypatch.setenv("SIGNALLENS_TRANSFORMER_DIR", str(tmp_path / "none"))
    result = predict_transformer("Headline", TEXT, language_code="en")
    assert result["available"] is False
    assert result["confidence_percent"] is None
    assert result["leaning"] is None


def test_predict_with_injected_scorer_and_uncertain_rule():
    result = predict_transformer(
        "Headline", TEXT, language_code="ur",
        scorer=lambda found, text: (0.60, 0.40))
    assert result["available"] is True
    assert result["leaning"] == "REAL"
    assert result["verdict"] == "Uncertain — verify"  # below 65%
    assert "Not factual proof" in result["note"]


def test_punjabi_transformer_not_run():
    result = predict_transformer(
        "", TEXT, language_code="pa",
        scorer=lambda found, text: (0.99, 0.01))
    assert result["available"] is False
    assert result["state"] == "language_not_supported"


def test_trained_folder_detected(tmp_path, monkeypatch):
    folder = tmp_path / "signallens-transformer-output"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({
        "_name_or_path": "microsoft/mdeberta-v3-base",
        "id2label": {"0": "FAKE", "1": "REAL"}}))
    (folder / "model.safetensors").write_bytes(b"fake-weights-for-test")
    (folder / "tokenizer.json").write_text("{}")
    (folder / "metrics.json").write_text(json.dumps({
        "model": "microsoft/mdeberta-v3-base",
        "parameter_count": 276000000}))
    monkeypatch.setenv("SIGNALLENS_TRANSFORMER_DIR", str(folder))
    status = transformer_status()
    assert status["model_files_present"] is True
    assert status["parameter_count"] == 276000000
    assert str(tmp_path) not in json.dumps(status)  # no absolute path leak


def _runner_capturing(captured):
    def runner(context, api_key):
        captured.update(context)
        report = {"status": "SUPPORTED",
                  "explanation": "Two outlets report it.",
                  "claims": [],
                  "citations": ["https://www.dawn.com/news/123",
                                "https://www.geo.tv/latest/456"],
                  "limitations": []}
        return {"raw": json.dumps(report),
                "agent_steps": [{"agent": n, "summary": "Done."}
                                for n in AGENT_NAMES]}
    return runner


def test_crew_context_carries_both_model_scores_not_as_evidence():
    captured = {}
    result = run_deep_check(
        "Budget deficit narrows", TEXT, ML, EVIDENCE,
        runner=_runner_capturing(captured),
        transformer_scorer=lambda found, text: (0.20, 0.80))
    scores = captured["model_scores"]
    assert scores["tfidf_logistic_regression"]["leaning"] == "REAL"
    # Transformer disagrees; it is context only, verdict still rests
    # on the two retrieved citations.
    assert scores["transformer_second_opinion"]["leaning"] == "FAKE"
    assert "Never use either score as evidence" in scores["note"]
    assert result["status"] == "SUPPORTED"
    assert result["transformer"]["available"] is True
    assert "CrewAI" in result["together_flow"]


def test_deep_check_still_works_without_transformer(monkeypatch, tmp_path):
    monkeypatch.setenv("SIGNALLENS_TRANSFORMER_DIR", str(tmp_path / "none"))
    captured = {}
    result = run_deep_check(
        "Budget deficit narrows", TEXT, ML, EVIDENCE,
        runner=_runner_capturing(captured))
    assert result["transformer"]["available"] is False
    assert result["status"] == "SUPPORTED"


def test_health_reports_transformer_status():
    app = create_app(evidence=False)
    data = app.test_client().get("/api/health").get_json()
    assert "transformer" in data
    assert "available" in data["transformer"]
    assert data["deep_check"]["transformer"]["state"] == \
        data["transformer"]["state"]
