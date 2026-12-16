"""CrewAI Deep Check tests.  CrewAI/LLM are always mocked here."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import create_app  # noqa: E402
from src.deep_check import (AGENT_NAMES, DeepCheckUnavailable,  # noqa: E402
                            run_deep_check, validate_report, build_context)

TEXT = ("The finance minister told parliament on Monday that the budget "
        "deficit narrowed during the last quarter, according to official "
        "figures released by the statistics bureau. Economists said tax "
        "revenue rose while public spending remained broadly unchanged.")
ML = {"verdict": "Real News", "leaning": "REAL", "confidence_percent": 88.0,
      "language": {"code": "en", "name": "English"}}
EVIDENCE = {
    "state": "supported", "headline": "Supported by trusted outlets",
    "summary": "Two outlets report this.",
    "trusted_matches": [
        {"source": "Dawn", "title": "Budget deficit narrows",
         "url": "https://www.dawn.com/news/123", "published": "today",
         "snippet": "Deficit narrowed."},
        {"source": "Geo News", "title": "Deficit falls",
         "url": "https://www.geo.tv/latest/456", "published": "today",
         "snippet": "Figures released."}],
    "factcheck_matches": [],
}


def fake_runner(context, api_key):
    assert api_key == "test-key"
    report = {
        "status": "SUPPORTED",
        "explanation": "Trusted outlets report the same figures. "
                       "See https://invented.example.com/fake for more.",
        "claims": [{"claim": "Deficit narrowed",
                    "finding": "Reported by Dawn.",
                    "citations": ["https://www.dawn.com/news/123",
                                  "https://invented.example.com/fake"]}],
        "citations": ["https://www.dawn.com/news/123",
                      "https://invented.example.com/fake"],
        "limitations": ["Index may lag."],
    }
    return {"raw": "Here is the report:\n" + json.dumps(report),
            "agent_steps": [{"agent": n, "summary": "Done."}
                            for n in AGENT_NAMES]}


def test_deep_check_mocked_crew_filters_invented_sources():
    result = run_deep_check("Budget deficit narrows", TEXT, ML, EVIDENCE,
                            runner=fake_runner)
    # Strict-editor rule 4: only one cited source (Dawn) survives,
    # so SUPPORTED is downgraded — one source is not final proof.
    assert result["status"] == "PARTLY SUPPORTED"
    assert "only one source" in result["explanation"].lower()
    assert result["citations"] == ["https://www.dawn.com/news/123"]
    assert "invented.example.com" not in json.dumps(result)
    assert len(result["agent_steps"]) == 12
    assert result["final_answer"]["generated_once"] is True
    assert result["ml_verdict_separate"] is True


def test_strong_verdict_without_evidence_is_downgraded():
    context = build_context("Headline", TEXT, ML,
                            {"state": "not_found", "trusted_matches": [],
                             "factcheck_matches": []})
    report = validate_report(
        {"status": "SUPPORTED", "explanation": "Trust me.",
         "citations": ["https://invented.example.com/x"]}, context)
    assert report["status"] == "UNVERIFIED"
    assert report["citations"] == []


def test_missing_setup_returns_clear_message(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    try:
        run_deep_check("Budget deficit narrows", TEXT, ML, EVIDENCE)
        raise AssertionError("should be unavailable without setup")
    except DeepCheckUnavailable as exc:
        assert exc.code in {"crewai_not_installed", "provider_key_missing"}
        assert exc.setup  # student setup steps included


def test_punjabi_deep_check_not_sent_outside():
    ml = dict(ML, language={"code": "pa", "name": "Punjabi"})
    try:
        run_deep_check("", TEXT, ml, EVIDENCE, runner=fake_runner)
        raise AssertionError("Punjabi deep check must be refused")
    except DeepCheckUnavailable as exc:
        assert exc.code == "language_not_searched"


def test_deep_check_api_with_mocked_runner():
    app = create_app(evidence=False, deep_runner=fake_runner)
    app.config["TESTING"] = True
    response = app.test_client().post(
        "/api/deep-check",
        json={"headline": "Budget deficit narrows", "text": TEXT})
    # evidence=False in tests, so no retrieved sources: honest UNVERIFIED
    assert response.status_code == 200, response.get_json()
    data = response.get_json()
    assert data["status"] == "UNVERIFIED"
    assert data["citations"] == []
    # One final answer only; ML rides in the stable combined panel.
    assert data["final_answer"]["verdict"] == "UNVERIFIED"
    assert "claim_verification" not in data
    assert data["combined"]["ml"]["status"] == "completed"
    assert data["ml_result"] == data["combined"]["ml"]


def test_deep_check_api_validation():
    app = create_app(evidence=False, deep_runner=fake_runner)
    app.config["TESTING"] = True
    client = app.test_client()
    assert client.post("/api/deep-check", json={"text": "short"}).status_code == 400
    assert client.post("/api/deep-check", data="x",
                       content_type="text/plain").status_code == 400


def test_health_reports_deep_check_without_key():
    app = create_app(evidence=False)
    data = app.test_client().get("/api/health").get_json()
    assert "deep_check" in data
    assert "gemini_key_set" in data["deep_check"]
    assert os.environ.get("GEMINI_API_KEY", "not-a-real-key") not in json.dumps(data)


def _runner_raising(message):
    def runner(context, api_key):
        raise RuntimeError(message)
    return runner


def test_gemini_errors_are_classified():
    cases = [
        ("API key not valid. Please pass a valid API key.",
         "gemini_key_invalid"),
        ("429 RESOURCE_EXHAUSTED quota exceeded", "gemini_quota"),
        ("models/gemini-x is not found for API version v1beta, model",
         "gemini_model_unavailable"),
        ("Connection reset by peer", "gemini_network"),
    ]
    for message, code in cases:
        try:
            run_deep_check("Headline", TEXT, ML, EVIDENCE,
                           runner=_runner_raising(message))
            raise AssertionError("should raise")
        except DeepCheckUnavailable as exc:
            assert exc.code == code, (message, exc.code)
            assert "normal result" in exc.message


def test_placeholder_key_counts_as_missing(monkeypatch):
    from src.deep_check import deep_check_status
    monkeypatch.setenv("GEMINI_API_KEY", "paste-key-here")
    assert deep_check_status()["gemini_key_set"] is False


def test_any_verdict_without_citations_downgraded():
    context = build_context("Headline", TEXT, ML, EVIDENCE)
    for status in ("MISLEADING", "OUT OF CONTEXT", "MIXED EVIDENCE",
                   "PARTLY SUPPORTED"):
        report = validate_report(
            {"status": status, "explanation": "100% certain this is true.",
             "citations": []}, context)
        assert report["status"] == "UNVERIFIED"
        assert "100%" not in report["explanation"]


def test_supported_with_cited_debunk_downgraded():
    evidence = dict(EVIDENCE)
    evidence["factcheck_matches"] = [
        {"source": "Soch", "title": "Claim is false",
         "url": "https://soch.example/check", "published": "today",
         "snippet": "Debunked.", "debunking": True}]
    context = build_context("Headline", TEXT, ML, evidence)
    report = validate_report(
        {"status": "SUPPORTED", "explanation": "Supported.",
         "citations": ["https://soch.example/check"]}, context)
    assert report["status"] == "MIXED EVIDENCE"
