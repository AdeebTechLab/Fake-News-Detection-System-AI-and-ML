"""Phase 2 Fast Check stabilisation tests.

Rate limits, security headers, structured logging without private
content, strict input typing, calibration maths, and the frozen
future-news scaffold.  No live search, no Gemini, no MongoDB.
"""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import create_app  # noqa: E402
from src.calibration import calibration_metrics, reliability_table  # noqa: E402
from src.future_news import evaluate_cases, validate_cases  # noqa: E402
from src.rate_limit import SlidingWindowLimiter  # noqa: E402

REAL_STYLE = (
    "The finance minister told parliament on Monday that the budget "
    "deficit narrowed during the last quarter, according to official "
    "figures released by the statistics bureau. Economists said tax "
    "revenue rose while public spending remained broadly unchanged."
)


def client(rate_limits=None):
    app = create_app(evidence=False, rate_limits=rate_limits)
    app.config["TESTING"] = True
    return app.test_client()


# ----------------------------------------------------------------------
# Rate limiting
# ----------------------------------------------------------------------
def test_predict_rate_limit_returns_clear_429():
    api = client(rate_limits={"predict": (2, 600)})
    for _ in range(2):
        response = api.post("/api/predict", json={"text": REAL_STYLE})
        assert response.status_code == 200
        assert response.headers["X-RateLimit-Limit"] == "2"
    response = api.post("/api/predict", json={"text": REAL_STYLE})
    assert response.status_code == 429
    data = response.get_json()
    assert data["code"] == "rate_limited"
    assert data["retry_after_seconds"] >= 1
    assert response.headers["Retry-After"] == str(
        data["retry_after_seconds"])
    assert response.headers["X-RateLimit-Remaining"] == "0"


def test_predict_url_rate_limit_is_separate_bucket():
    api = client(rate_limits={"predict": (1, 600),
                              "predict_url": (1, 600)})
    assert api.post("/api/predict",
                    json={"text": REAL_STYLE}).status_code == 200
    # predict bucket exhausted, predict-url bucket still fresh: the
    # request reaches validation (400 for missing url), not 429.
    assert api.post("/api/predict",
                    json={"text": REAL_STYLE}).status_code == 429
    assert api.post("/api/predict-url", json={}).status_code == 400
    assert api.post("/api/predict-url", json={}).status_code == 429


def test_rate_limit_is_per_ip():
    api = client(rate_limits={"predict": (1, 600)})
    assert api.post("/api/predict", json={"text": REAL_STYLE},
                    environ_base={"REMOTE_ADDR": "203.0.113.1"}
                    ).status_code == 200
    assert api.post("/api/predict", json={"text": REAL_STYLE},
                    environ_base={"REMOTE_ADDR": "203.0.113.1"}
                    ).status_code == 429
    assert api.post("/api/predict", json={"text": REAL_STYLE},
                    environ_base={"REMOTE_ADDR": "203.0.113.2"}
                    ).status_code == 200


def test_limiter_window_slides_and_memory_is_bounded():
    clock = [1000.0]
    limiter = SlidingWindowLimiter(max_keys=3, clock=lambda: clock[0])
    assert limiter.check("a", 1, 60).allowed
    assert not limiter.check("a", 1, 60).allowed
    clock[0] += 61
    assert limiter.check("a", 1, 60).allowed
    for key in ("b", "c", "d", "e"):
        limiter.check(key, 1, 60)
    assert len(limiter._hits) <= 3


def test_forwarded_for_ignored_without_trust_proxy(monkeypatch):
    monkeypatch.delenv("SIGNALLENS_TRUST_PROXY", raising=False)
    api = client(rate_limits={"predict": (1, 600)})
    headers = {"X-Forwarded-For": "198.51.100.9"}
    assert api.post("/api/predict", json={"text": REAL_STYLE},
                    headers=headers).status_code == 200
    # Spoofing a different forwarded IP must not dodge the limit.
    headers = {"X-Forwarded-For": "198.51.100.10"}
    assert api.post("/api/predict", json={"text": REAL_STYLE},
                    headers=headers).status_code == 429


# ----------------------------------------------------------------------
# Security headers
# ----------------------------------------------------------------------
def test_security_headers_and_strict_csp():
    response = client().get("/")
    csp = response.headers["Content-Security-Policy"]
    assert "default-src 'none'" in csp
    assert "script-src 'self'" in csp
    assert "unsafe-inline" not in csp
    assert "frame-ancestors 'self'" in csp
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "SAMEORIGIN"
    assert "camera=()" in response.headers["Permissions-Policy"]
    assert response.headers["X-Request-ID"]
    # Examples travel as JSON data, not executable inline script.
    assert b'id="signallens-examples"' in response.data
    assert b"window.SIGNALLENS_EXAMPLES" not in response.data


def test_hsts_only_on_https(monkeypatch):
    monkeypatch.delenv("SIGNALLENS_HSTS", raising=False)
    api = client()
    plain = api.get("/api/health")
    assert "Strict-Transport-Security" not in plain.headers
    assert plain.headers["Cache-Control"] == "no-store"
    secure = api.get("/api/health", base_url="https://example.test")
    assert "max-age=31536000" in secure.headers[
        "Strict-Transport-Security"]


# ----------------------------------------------------------------------
# Structured logging without private content
# ----------------------------------------------------------------------
def test_request_log_is_structured_and_content_free(caplog):
    secret_text = REAL_STYLE + " UNIQUEPRIVATEWORD"
    with caplog.at_level(logging.INFO, logger="signallens"):
        response = client().post(
            "/api/predict?token=should-not-appear",
            json={"headline": "UNIQUEHEADLINE", "text": secret_text})
    assert response.status_code == 200
    records = [json.loads(record.message) for record in caplog.records
               if record.name == "signallens"]
    assert records, "expected a structured request log line"
    record = records[-1]
    assert record["event"] == "http_request"
    assert record["path"] == "/api/predict"
    assert record["status"] == 200
    assert record["request_id"] == response.headers["X-Request-ID"]
    blob = json.dumps(records)
    assert "UNIQUEPRIVATEWORD" not in blob
    assert "UNIQUEHEADLINE" not in blob
    assert "should-not-appear" not in blob
    assert "127.0.0.1" not in blob  # client IP is hashed


# ----------------------------------------------------------------------
# Input hardening
# ----------------------------------------------------------------------
def test_non_string_fields_rejected_not_coerced():
    api = client()
    for payload in ({"text": 12345}, {"headline": ["x"], "text": REAL_STYLE},
                    {"text": {"a": 1}}, {"text": REAL_STYLE,
                                          "evidence": "yes"}):
        response = api.post("/api/predict", json=payload)
        assert response.status_code == 400
        assert response.get_json()["code"] == "invalid_input"


def test_url_type_and_length_hardening():
    api = client()
    assert api.post("/api/predict-url",
                    json={"url": 42}).status_code == 400
    response = api.post("/api/predict-url",
                        json={"url": "https://example.com/" + "a" * 3000})
    assert response.status_code == 400
    assert response.get_json()["code"] == "invalid_input"


def test_model_performance_includes_calibration():
    data = client().get("/api/model-performance").get_json()
    assert "calibration" in data
    if data["calibration"] is not None:
        current = data["calibration"]["english_current_holdout"]
        assert current["samples"] == 423
        assert 0 <= current["brier_score"] <= 0.25
        assert 0 <= current["expected_calibration_error"] <= 1


# ----------------------------------------------------------------------
# Calibration maths
# ----------------------------------------------------------------------
def test_calibration_perfect_and_useless():
    perfect = calibration_metrics([1, 1, 0, 0], [1.0, 0.99, 0.01, 0.0])
    assert perfect["brier_score"] < 0.001
    assert perfect["expected_calibration_error"] < 0.02
    assert perfect["accuracy_at_0_5"] == 1.0
    useless = calibration_metrics([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5])
    assert useless["brier_score"] == 0.25
    assert useless["expected_calibration_error"] == 0.0


def test_calibration_overconfidence_is_visible():
    # Says 95% REAL every time, right only half the time.
    metrics = calibration_metrics([1, 0] * 10, [0.95] * 20)
    assert metrics["expected_calibration_error"] > 0.4
    table = reliability_table([1, 0] * 10, [0.95] * 20)
    top = table[-1]
    assert top["count"] == 20
    assert top["observed_real_rate"] == 0.5


def test_calibration_rejects_bad_inputs():
    for labels, probs in (([1], [0.5, 0.5]), ([2], [0.5]), ([1], [1.5]),
                          ([], [])):
        try:
            calibration_metrics(labels, probs)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


# ----------------------------------------------------------------------
# Frozen future-news scaffold
# ----------------------------------------------------------------------
def _future_case(**overrides):
    case = {
        "id": "en-2027-01-01-test", "language": "en",
        "category": "genuine_current_news",
        "headline": "Council approves budget",
        "text": REAL_STYLE,
        "source_url": "https://example.com/news/1",
        "publisher": "Example News", "published_at": "2027-01-01",
        "collected_at": "2027-01-02", "expected_verdict": "REAL",
        "label_source": "Publisher article",
    }
    case.update(overrides)
    return case


def test_future_news_validation_rules():
    assert validate_cases({"cases": []}) == []
    assert validate_cases({"cases": [_future_case()]}) == []
    old = validate_cases({"cases": [_future_case(
        published_at="2026-12-01", collected_at="2026-12-02")]})
    assert any("freeze date" in error for error in old)
    trained = validate_cases({"cases": [_future_case(
        used_for_training=True)]})
    assert any("no longer an unseen" in error for error in trained)
    missing = validate_cases({"cases": [_future_case(source_url="")]})
    assert any("source_url" in error for error in missing)
    duplicate = validate_cases(
        {"cases": [_future_case(), _future_case()]})
    assert any("duplicate" in error for error in duplicate)


def test_future_news_empty_set_accuracy_is_null():
    class StubPredictor:
        def predict(self, headline, text):
            raise AssertionError("must not predict with no cases")

    summary = evaluate_cases([], StubPredictor())
    assert summary["cases"] == 0
    assert summary["accuracy"] is None
