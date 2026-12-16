"""ML + CrewAI together: one stable combined panel for success,
provider/setup failure, background jobs, and Punjabi refusal.
CrewAI/provider/network are mocked; no live provider is claimed."""

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import create_app  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEXT = ("The finance minister told parliament on Monday that the budget "
        "deficit narrowed during the last quarter, according to official "
        "figures released by the statistics bureau. Economists said tax "
        "revenue rose while public spending remained broadly unchanged.")
REMOVED_SCRIPT = re.compile("[\u0900-\u097f\ua8e0-\ua8ff\u0a00-\u0a7f]")


def _runner(context, api_key):
    # The agents must receive ML + transformer + evidence/claims data.
    assert context["model_scores"]["tfidf_logistic_regression"]
    assert "transformer_second_opinion" in context["model_scores"]
    assert "retrieved_sources" in context
    return {"raw": json.dumps({
        "status": "UNVERIFIED",
        "explanation": "No retrieved source proves this claim yet.",
        "claims": [], "citations": [], "limitations": []})}


def _transformer(found, text):
    return (0.815, 0.185)


def _assert_combined(data, crewai_status):
    combined = data["combined"]
    assert combined["mode"] == "ml_crewai_together"
    assert combined["one_click"] is True
    assert [step["id"] for step in combined["steps"]] == [
        "ml_tfidf", "transformer", "evidence_claims", "crewai",
        "final_answer"]
    assert combined["ml"]["status"] == "completed"
    assert combined["ml"]["confidence_percent"] is not None
    assert "not evidence" in combined["ml"]["note"]
    assert combined["transformer"]["status"] in {
        "completed", "unavailable"}
    assert combined["evidence"]["claims"]["status"]
    assert combined["crewai"]["status"] == crewai_status
    assert combined["crewai"]["agent_count"] == 12
    assert combined["final_answer"]["generated_once"] is True
    assert data["final_answer"] == combined["final_answer"]
    assert data["one_final_answer"] is True
    assert not REMOVED_SCRIPT.search(json.dumps(data))


def test_combined_success_includes_ml_transformer_evidence_crewai():
    app = create_app(evidence=False, deep_runner=_runner,
                     transformer_scorer=_transformer)
    response = app.test_client().post(
        "/api/deep-check",
        json={"headline": "Budget deficit narrows", "text": TEXT})
    assert response.status_code == 200, response.get_json()
    data = response.get_json()
    _assert_combined(data, "completed")
    assert data["combined"]["transformer"]["available"] is True
    assert data["combined"]["crewai"]["provider"] == "gemini"
    assert data["final_answer"]["verdict"] == "UNVERIFIED"


def test_combined_failure_still_shows_ml_and_exact_blocker(monkeypatch):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    app = create_app(evidence=False, transformer_scorer=_transformer)
    response = app.test_client().post(
        "/api/deep-check",
        json={"headline": "Budget deficit narrows", "text": TEXT})
    assert response.status_code == 503
    data = response.get_json()
    _assert_combined(data, "blocked")
    assert data["code"] in {"crewai_not_installed",
                            "provider_key_missing"}
    assert data["combined"]["crewai"]["code"] == data["code"]
    assert data["combined"]["crewai"]["message"] == data["error"]
    assert data["combined"]["transformer"]["available"] is True
    assert data["final_answer"]["verdict"] == "UNVERIFIED"
    assert data["final_answer"]["source"] == "ml_evidence_fallback"


def test_combined_background_failure_keeps_ml(monkeypatch):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    app = create_app(evidence=False, transformer_scorer=_transformer)
    client = app.test_client()
    started = client.post(
        "/api/deep-check",
        json={"headline": "Budget deficit narrows", "text": TEXT,
              "async": True})
    assert started.status_code == 202
    job = started.get_json()
    for _ in range(50):
        polled = client.get(job["status_url"]).get_json()
        if polled["status"] in {"completed", "failed"}:
            break
        time.sleep(0.02)
    assert polled["status"] == "failed"
    _assert_combined(polled["error"], "blocked")


def test_combined_punjabi_refused_but_ml_shown():
    app = create_app(evidence=False, deep_runner=_runner)
    text = " ".join(["ਪੰਜਾਬ ਸਰਕਾਰ ਨੇ ਨਵੀਂ ਯੋਜਨਾ ਦਾ ਐਲਾਨ ਕੀਤਾ ਹੈ"] * 8)
    response = app.test_client().post(
        "/api/deep-check", json={"headline": "", "text": text})
    assert response.status_code == 503
    data = response.get_json()
    _assert_combined(data, "refused")
    assert data["code"] == "language_not_searched"
    assert data["combined"]["ml"]["language"] == "Punjabi"
    assert data["final_answer"]["verdict"] == "UNVERIFIED"


def test_ui_one_click_combined_panel():
    html = (ROOT / "templates" / "index.html").read_text("utf-8")
    js = (ROOT / "static" / "js" / "app.js").read_text("utf-8")
    css = (ROOT / "static" / "css" / "style.css").read_text("utf-8")
    assert html.count("Run ML + CrewAI together") >= 3
    assert 'id="combined-button"' in html
    assert 'id="combined-link-button"' in html
    assert 'id="combined-output"' in html
    assert "renderCombinedPanel" in js
    assert "runCombinedTogether" in js
    assert "1. TF-IDF ML model" in js
    assert "2. Transformer second opinion" in js
    assert "3. Live evidence + claims" in js
    assert "4. CrewAI 12 agents" in js
    assert "5. One final answer" in js
    assert js.count("deep-final-verdict") == 1
    assert ".combined-grid" in css
    assert not REMOVED_SCRIPT.search(html)
