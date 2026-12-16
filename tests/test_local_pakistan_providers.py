"""Local-after-pull, Pakistani evidence, history privacy, Deep Check
jobs, and Gemini->Groq fallback regression tests.

All provider/search/database work is mocked.  No real API key,
MongoDB, Gemini, Groq, or network access is used.
"""

import json
import time
import urllib.parse
from pathlib import Path
from xml.sax.saxutils import escape

from app import create_app
from src.deep_check import (DeepCheckUnavailable, _groq_crew_model,
                            deep_check_status, run_deep_check)
from src import evidence as evidence_module
from src.evidence import classify_source, search_evidence
from src.overall import build_overall
from src.source_trust import source_trust
from test_database import REAL_STYLE, client_with, fake_database
from test_deep_check import TEXT, fake_runner
from test_short_announcement import E_BIKE

ROOT = Path(__file__).resolve().parent.parent


def setup_function():
    evidence_module._cache.clear()
ML = {"verdict": "Real News", "leaning": "REAL",
      "confidence_percent": 88.0,
      "language": {"code": "en", "name": "English"}}
EVIDENCE = {"state": "not_found", "trusted_matches": [],
            "factcheck_matches": [], "official_matches": []}


def rss(items):
    body = "".join(
        "<item>"
        f"<title>{escape(title)}</title><link>{escape(url)}</link>"
        f"<description>{escape(snippet)}</description>"
        "<pubDate>Wed, 16 Dec 2026 10:00:00 GMT</pubDate>"
        "</item>"
        for title, url, snippet in items)
    return f"<rss><channel>{body}</channel></rss>"


# ------------------------------------------------------------------
# Clean example, CI, and local script
def test_env_example_placeholders_and_provider_vars():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in ("GEMINI_API_KEY=replace_with_your_gemini_key",
                 "GROQ_API_KEY=replace_with_your_groq_key",
                 "MONGODB_URI=replace_with_your_mongodb_uri",
                 "SIGNALLENS_GROQ_MODEL=openai/gpt-oss-120b",
                 "SIGNALLENS_ADMIN_TOKEN=replace_with_your_admin_token"):
        assert name in text
    assert "AIza" not in text
    assert "gsk_" not in text
    assert "mongodb+srv://" not in text


def test_ci_runs_full_pytest_python312_without_secrets():
    text = (ROOT / ".github/workflows/tests.yml").read_text(
        encoding="utf-8")
    assert 'python-version: "3.12"' in text
    assert "python -m pytest -q" in text
    assert "secrets." not in text
    assert "cache: pip" in text


def test_run_local_script_is_safe_and_local_only():
    text = (ROOT / "run_local.ps1").read_text(encoding="utf-8")
    assert ".venv-crew" in text
    assert "Copy-Item \".\\.env.example\" \".\\.env\"" in text
    assert "signallens-transformer-output" in text
    assert "/api/health" in text
    assert "5025..5099" in text
    assert "Remove-Item" not in text
    assert "requirements-transformer" not in text
    assert "render" not in text.lower()


# ------------------------------------------------------------------
# Pakistani evidence correctness (mocked search)
def test_pakistani_outlets_classified_in_both_lists():
    cases = {
        "https://www.pakistantoday.com.pk/story": "Pakistan Today",
        "https://humnews.pk/story": "Hum News",
        "https://www.aaj.tv/story": "Aaj News",
        "https://dunyanews.tv/story": "Dunya News",
        "https://www.express.pk/story": "Express News",
        "https://jang.com.pk/story": "Daily Jang",
        "https://www.bolnews.com/story": "BOL News",
        "https://bikes.punjab.gov.pk/": "CM Punjab E-Bike Scheme",
    }
    for url, publisher in cases.items():
        assert classify_source(url)["publisher"] == publisher
        expected = ("Official government website"
                    if url.endswith("punjab.gov.pk/")
                    else publisher)
        assert source_trust(url)["known_outlet"] == expected


def test_ebike_official_and_trusted_pakistani_evidence_supported():
    seen_urls = []

    def fetcher(url):
        seen_urls.append(url)
        query = urllib.parse.unquote(url).lower()
        if "site:gov.pk" in query:
            return rss([(
                "Maryam Nawaz Punjab e-bike scheme 100000 electric "
                "bikes 90000 subsidy",
                "https://bikes.punjab.gov.pk/scheme",
                "Punjab government e-bike subsidy and ballot details.")])
        if "site:dawn.com" in query:
            return rss([
                ("Punjab cabinet approves Maryam Nawaz electric bike "
                 "financing for students",
                 "https://www.dawn.com/news/ebike",
                 "100000 bikes, 90000 subsidy, zero interest."),
                ("ARY report: Punjab scooty ballot opens for applicants",
                 "https://arynews.tv/ebike",
                 "Maryam Nawaz scheme offers 100000 electric bikes."),
                ("Business Recorder: subsidy terms for Punjab riders",
                 "https://www.brecorder.com/ebike",
                 "90000 subsidy and monthly instalment details."),
            ])
        return rss([])

    result = search_evidence("", E_BIKE, fetcher=fetcher)
    assert result["state"] == "supported"
    assert result["official_matches"][0]["domain"] == \
        "bikes.punjab.gov.pk"
    assert result["independent_source_count"] >= 3
    assert any("gl=PK" in url and "ceid=PK:en" in url
               for url in seen_urls)
    assert any("Pakistan" in urllib.parse.unquote(url)
               for url in seen_urls)
    overall = build_overall(
        {"leaning": "FAKE", "reliability": "Low"}, result)
    assert overall["status"] == "supported"
    assert overall["headline"] == "Evidence supports this claim"


def test_pakistani_debunk_overrides_real_style_leaning():
    claim = ("Punjab government will give every student in Lahore a "
             "free laptop and 50000 rupees on 20 December 2026.")

    def fetcher(url):
        query = urllib.parse.unquote(url).lower()
        if "sochfactcheck" in query or "fact" in query:
            return rss([(
                "Fact check: Punjab free laptop 50000 rupees claim "
                "is false",
                "https://sochfactcheck.com/punjab-laptop",
                "No Punjab government announcement supports the "
                "Lahore laptop claim.")])
        return rss([])

    result = search_evidence("", claim, fetcher=fetcher)
    assert result["state"] == "fact_check_found"
    assert result["factcheck_matches"][0]["debunks_claim"] is True
    overall = build_overall(
        {"leaning": "REAL", "reliability": "High"}, result)
    assert overall["status"] == "contradicted"


def test_missing_pakistani_evidence_is_unverified_never_fake():
    claim = ("Karachi port will close for 45 days from 1 January "
             "2027, officials announced in Pakistan.")
    irrelevant = rss([(
        "Cricket team wins match in Dubai",
        "https://www.dawn.com/news/cricket",
        "A sports report with no port announcement.")])
    result = search_evidence("", claim, fetcher=lambda url: irrelevant)
    assert result["state"] == "not_found"
    overall = build_overall(
        {"leaning": "FAKE", "reliability": "High"}, result)
    assert overall["status"] == "unverified"
    assert "fake" not in overall["headline"].lower()


def test_copied_pakistani_reports_count_once():
    title = ("Maryam Nawaz Punjab e-bike scheme 100000 electric "
             "bikes subsidy announced")

    def fetcher(url):
        query = urllib.parse.unquote(url).lower()
        if "site:dawn.com" in query:
            return rss([
                (title, "https://www.dawn.com/news/copy1",
                 "Punjab e-bike scheme details."),
                (title, "https://arynews.tv/copy2",
                 "Punjab e-bike scheme details."),
                (title, "https://www.geo.tv/copy3",
                 "Punjab e-bike scheme details."),
            ])
        return rss([])

    result = search_evidence("", E_BIKE, fetcher=fetcher)
    assert result["independent_source_count"] == 1
    assert result["state"] == "one_trusted"
    assert result["trusted_matches"][0]["syndicated_copies"] == 2


# ------------------------------------------------------------------
# History privacy
def test_history_private_in_production_without_token(monkeypatch):
    monkeypatch.setenv("SIGNALLENS_ENV", "production")
    monkeypatch.delenv("SIGNALLENS_PUBLIC_HISTORY", raising=False)
    monkeypatch.delenv("SIGNALLENS_ADMIN_TOKEN", raising=False)
    client = client_with(fake_database())
    data = client.post("/api/predict", json={"text": REAL_STYLE})
    analysis_id = data.get_json()["analysis_id"]
    assert client.get("/api/history").status_code == 403
    assert client.get(
        f"/api/analysis/{analysis_id}").status_code == 403
    health = client.get("/api/health").get_json()
    assert health["storage"]["history_readable"] is False
    # Feedback submission remains available; reads stay protected.
    feedback = client.post(
        f"/api/analysis/{analysis_id}/feedback",
        json={"corrected_status": "REAL"})
    assert feedback.status_code == 201


def test_history_admin_token_and_public_opt_in(monkeypatch):
    monkeypatch.setenv("SIGNALLENS_ENV", "production")
    monkeypatch.setenv("SIGNALLENS_ADMIN_TOKEN",
                       "local-test-admin-token-123456")
    monkeypatch.delenv("SIGNALLENS_PUBLIC_HISTORY", raising=False)
    client = client_with(fake_database())
    client.post("/api/predict", json={"text": REAL_STYLE})
    assert client.get(
        "/api/history",
        headers={"X-SignalLens-Admin-Token": "wrong-token"}
    ).status_code == 403
    assert client.get(
        "/api/history",
        headers={"X-SignalLens-Admin-Token":
                 "local-test-admin-token-123456"}
    ).status_code == 200
    monkeypatch.setenv("SIGNALLENS_PUBLIC_HISTORY", "1")
    assert client.get("/api/history").status_code == 200


def test_history_placeholder_admin_token_never_works(monkeypatch):
    monkeypatch.setenv("SIGNALLENS_ENV", "production")
    monkeypatch.setenv("SIGNALLENS_ADMIN_TOKEN",
                       "replace_with_your_admin_token")
    monkeypatch.delenv("SIGNALLENS_PUBLIC_HISTORY", raising=False)
    client = client_with(fake_database())
    assert client.get(
        "/api/history",
        headers={"X-SignalLens-Admin-Token":
                 "replace_with_your_admin_token"}
    ).status_code == 403


# ------------------------------------------------------------------
# Deep Check background jobs
def test_deep_check_async_job_polling_one_final_answer():
    app = create_app(evidence=False, deep_runner=fake_runner)
    app.config["TESTING"] = True
    client = app.test_client()
    started = client.post(
        "/api/deep-check",
        json={"headline": "Budget deficit narrows", "text": TEXT,
              "async": True})
    assert started.status_code == 202
    job = started.get_json()
    assert job["status"] in {"queued", "running", "completed"}
    for _ in range(50):
        polled = client.get(job["status_url"]).get_json()
        if polled["status"] == "completed":
            break
        time.sleep(0.02)
    assert polled["status"] == "completed"
    result = polled["result"]
    assert result["final_answer"]["generated_once"] is True
    assert result["provider"] == "gemini"
    assert "claim_verification" not in result
    assert client.get("/api/deep-check/not-a-job").status_code == 404


# ------------------------------------------------------------------
# Gemini -> Groq fallback
def provider_success(calls):
    def runner(context, provider):
        calls.append(provider["name"])
        return {"raw": json.dumps({
            "status": "UNVERIFIED",
            "explanation": "No matching source was retrieved.",
            "claims": [], "citations": [], "limitations": []})}
    return runner


def set_keys(monkeypatch, gemini=True, groq=True):
    if gemini:
        monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key-123456")
    else:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    if groq:
        monkeypatch.setenv("GROQ_API_KEY", "groq-test-key-123456")
    else:
        monkeypatch.delenv("GROQ_API_KEY", raising=False)


def test_gemini_success_does_not_call_groq(monkeypatch):
    set_keys(monkeypatch)
    calls = []
    result = run_deep_check(
        "Headline", TEXT, ML, EVIDENCE,
        provider_runner=provider_success(calls))
    assert calls == ["gemini"]
    assert result["provider"] == "gemini"
    assert result["fallback_used"] is False
    assert "gemini-test-key" not in json.dumps(result)
    assert "groq-test-key" not in json.dumps(result)


def test_gemini_quota_falls_back_to_groq_one_answer(monkeypatch):
    set_keys(monkeypatch)
    calls = []

    def runner(context, provider):
        calls.append(provider["name"])
        if provider["name"] == "gemini":
            raise RuntimeError("429 quota RESOURCE_EXHAUSTED")
        return provider_success([])(context, provider)

    result = run_deep_check(
        "Headline", TEXT, ML, EVIDENCE, provider_runner=runner)
    assert calls == ["gemini", "groq"]
    assert result["provider"] == "groq"
    assert result["provider_label"] == "Groq"
    assert result["fallback_used"] is True
    assert result["final_answer"]["provider"] == "groq"
    assert result["final_answer"]["generated_once"] is True
    assert any("reran" in note for note in result["limitations"])


def test_gemini_timeout_falls_back_to_groq(monkeypatch):
    set_keys(monkeypatch)
    monkeypatch.setenv("SIGNALLENS_DEEP_TIMEOUT", "0.6")
    monkeypatch.setenv("SIGNALLENS_DEEP_PROVIDER_TIMEOUT", "0.1")
    calls = []

    def runner(context, provider):
        calls.append(provider["name"])
        if provider["name"] == "gemini":
            time.sleep(0.25)
        return provider_success([])(context, provider)

    result = run_deep_check(
        "Headline", TEXT, ML, EVIDENCE, provider_runner=runner)
    assert calls == ["gemini", "groq"]
    assert result["provider"] == "groq"
    time.sleep(0.3)  # let abandoned mock thread release the lock


def test_gemini_invalid_output_falls_back_to_groq(monkeypatch):
    set_keys(monkeypatch)
    calls = []

    def runner(context, provider):
        calls.append(provider["name"])
        if provider["name"] == "gemini":
            return {"raw": ""}
        return provider_success([])(context, provider)

    result = run_deep_check(
        "Headline", TEXT, ML, EVIDENCE, provider_runner=runner)
    assert calls == ["gemini", "groq"]
    assert result["provider_attempts"][0]["code"] == \
        "gemini_invalid_output"


def test_gemini_missing_uses_groq_directly(monkeypatch):
    set_keys(monkeypatch, gemini=False, groq=True)
    calls = []
    result = run_deep_check(
        "Headline", TEXT, ML, EVIDENCE,
        provider_runner=provider_success(calls))
    assert calls == ["groq"]
    assert result["model"] == "openai/gpt-oss-120b"


def test_both_provider_keys_missing_clear_setup(monkeypatch):
    set_keys(monkeypatch, gemini=False, groq=False)
    try:
        run_deep_check("Headline", TEXT, ML, EVIDENCE,
                       provider_runner=provider_success([]))
        raise AssertionError("should require a provider key")
    except DeepCheckUnavailable as exc:
        assert exc.code == "provider_key_missing"
        assert "Gemini or Groq" in exc.message
        assert "normal check" in exc.message


def test_both_providers_fail_reports_both_reasons(monkeypatch):
    set_keys(monkeypatch)

    def runner(context, provider):
        if provider["name"] == "gemini":
            raise RuntimeError("429 quota exceeded")
        raise RuntimeError("connection reset by peer")

    try:
        run_deep_check("Headline", TEXT, ML, EVIDENCE,
                       provider_runner=runner)
        raise AssertionError("both providers should fail")
    except DeepCheckUnavailable as exc:
        assert exc.code == "deep_check_providers_failed"
        assert "Gemini quota" in exc.message
        assert "could not reach Groq" in exc.message
        assert "normal result" in exc.message


def test_placeholder_provider_keys_count_as_unset(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY",
                       "replace_with_your_gemini_key")
    monkeypatch.setenv("GROQ_API_KEY", "replace_with_your_groq_key")
    status = deep_check_status()
    assert status["gemini_key_set"] is False
    assert status["groq_key_set"] is False
    assert status["configured_providers"] == []
    assert status["provider_order"] == ["gemini", "groq"]
    assert "replace_with" not in json.dumps(status)


def test_groq_crew_model_wiring(monkeypatch):
    monkeypatch.delenv("SIGNALLENS_GROQ_MODEL", raising=False)
    assert _groq_crew_model() == "openai/openai/gpt-oss-120b"
    monkeypatch.setenv("SIGNALLENS_GROQ_MODEL",
                       "llama-3.3-70b-versatile")
    assert _groq_crew_model() == \
        "openai/llama-3.3-70b-versatile"
