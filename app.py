"""SignalLens — Flask web application.

Run locally:   python app.py            ->  http://127.0.0.1:5000
Production:    gunicorn app:app         (see README / render.yaml)

Routes
------
GET  /              Web interface
GET  /api/health    Service + model status (for deployment checks)
GET  /api/model     Model card: dataset, comparison table, holdout scores
POST /api/predict   {"headline": "...", "text": "..."} -> verdict JSON
                      plus "evidence": live trusted-outlet/fact-check
                      search, reported separately from the ML verdict
                      (send "evidence": false to skip the live search)
POST /api/predict-url {"url": "https://..."} -> verdict JSON + source info
                      (YouTube transcript, X post, or news-article text
                      is extracted from the link first)
POST /api/deep-check  {"headline": "...", "text": "..."} or {"url": "..."}
                      -> optional CrewAI agent report grounded in the
                      ML result + retrieved evidence (needs CrewAI +
                      GEMINI_API_KEY; normal check needs neither).
                      Send {"async": true} for a background job (202 +
                      job_id), then poll the status route below.  The
                      default synchronous response is kept for API
                      compatibility.
GET  /api/deep-check/<job_id>  Background Deep Check job status/result
GET  /api/history     Paginated saved analyses (MongoDB, optional;
                      private by default in production)
GET  /api/analysis/<id>  One saved analysis with prediction/evidence
                      (same history-privacy guard)
POST /api/analysis/<id>/feedback  Save a correction (MongoDB)
POST /api/verify-claims {"headline": "...", "text": "..."} -> Phase 4
                      claim-by-claim verification report (also included
                      in /api/predict and /api/predict-url responses as
                      "claim_verification"; send "claims": false to skip)
GET  /api/languages   Supported languages
GET  /api/model-performance  Held-out metrics per language

MongoDB is optional: with no MONGODB_URI the app runs exactly as
before, responses carry "analysis_id": null, and storage status in
/api/health says so honestly.  Full submitted text is not stored by
default (see MONGODB_GUIDE.md).

Phase 2 stabilisation: per-IP rate limits on the Fast Check endpoints
(clear 429 JSON + Retry-After), strict CSP/security headers (HSTS on
HTTPS only), structured JSON request logs that never contain submitted
text, URLs or secrets, and stricter input typing.  See PHASE2_GUIDE.md.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, g, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from src.env_loader import is_placeholder_value, load_project_env

# Load the private project-root .env (beside this file) BEFORE the
# feature modules read GEMINI_API_KEY / MONGODB_URI.  Values already
# set in PowerShell or by the hosting dashboard always win, and no
# value is ever printed.  See .env.example.
load_project_env(Path(__file__).resolve().parent)

from src.content_signals import date_context
from src.database import SignalLensDatabase, valid_id
from src.collection_log import build_collection_log
from src.deep_check import (AGENT_ROLES, DeepCheckUnavailable,
                            dataset_and_model_record,
                            deep_check_status, run_deep_check)
from src.deep_jobs import DeepCheckJobStore, job_ttl_seconds
from src.claims import verify_claims
from src.combined import build_combined, fallback_final_answer
from src.evidence import search_evidence
from src.link_extractor import LinkExtractionError, extract_from_url
from src.overall import build_overall
from src.predictor import ModelNotReadyError, NewsPredictor
from src.rate_limit import SlidingWindowLimiter, env_int
from src.source_trust import source_trust
from src.transformer_inference import (predict_transformer,
                                       transformer_status)

logger = logging.getLogger("signallens")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(os.environ.get("SIGNALLENS_LOG_LEVEL", "INFO").upper()
                    if os.environ.get("SIGNALLENS_LOG_LEVEL", "").upper()
                    in logging.getLevelNamesMapping() else logging.INFO)
    logger.propagate = False
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_CALIBRATION_PATH = (Path(__file__).resolve().parent
                     / "reports" / "calibration.json")

# Script range removed from the supported scope; never echo it back in
# source metadata/previews shown on screen.
_UNSUPPORTED_SCRIPT_RE = re.compile("[\u0900-\u097f\ua8e0-\ua8ff\u0a00-\u0a7f]+")


def _screen_safe(value: str) -> str:
    return " ".join(_UNSUPPORTED_SCRIPT_RE.sub(" ", value or "").split())

MAX_HEADLINE_CHARS = 500
MAX_TEXT_CHARS = 30_000
MAX_URL_CHARS = 2_048
MIN_TOTAL_CHARS = 30

# Strict CSP: the page loads only its own CSS/JS (examples travel in a
# JSON data block, not executable inline script) and talks only to its
# own API.  Evidence/source links are plain <a href> navigation, which
# CSP does not block.
CONTENT_SECURITY_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; "
    "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
    "base-uri 'none'; form-action 'self'; frame-ancestors 'self'"
)

# Fast Check rate limits (per IP, sliding window).  Generous for a
# human reader; a brake on scripted hammering of the
# model, link fetcher and evidence search.  Override via environment:
# SIGNALLENS_PREDICT_LIMIT / SIGNALLENS_PREDICT_URL_LIMIT /
# SIGNALLENS_RATE_WINDOW_SECONDS.  Per-process: two Gunicorn workers
# means at most twice the configured limit (see PHASE2_GUIDE.md).
DEFAULT_RATE_LIMITS = {
    "predict": (60, 600),
    "predict_url": (30, 600),
    "deep_check": (3, 600),
    "deep_status": (180, 600),
    "verify_claims": (30, 600),
    "history": (60, 600),
    "feedback": (10, 600),
}

EXAMPLES = [
    {
        "id": "real-example",
        "label": "Try a real-style report",
        "headline": "Senate approves infrastructure bill after months of negotiation",
        "text": (
            "WASHINGTON - The Senate voted on Thursday to approve a bipartisan "
            "infrastructure bill, sending the measure to the president for his "
            "signature after months of negotiation between party leaders. The "
            "bill authorizes funding for roads, bridges, public transit and "
            "broadband networks over the next five years, according to a "
            "summary released by the committee. Lawmakers from both parties "
            "praised the agreement during the debate, while critics raised "
            "concerns about the cost and the timeline for completing the "
            "projects. The president said in a statement that the legislation "
            "would create jobs and modernize the country's transportation "
            "system. Officials said work on the first projects could begin "
            "early next year, subject to approval by state and local "
            "governments."
        ),
    },
    {
        "id": "fake-example",
        "label": "Try a fake-style story",
        "headline": "SHOCKING: Secret cure they don't want you to know about!!!",
        "text": (
            "You will not believe what doctors are hiding from you! A miracle "
            "drink discovered by a brave whistleblower cures every disease "
            "overnight, but the corrupt media refuses to report it because "
            "big companies would lose billions. Thousands of people already "
            "tried this secret remedy and their illnesses vanished in one "
            "day. Share this before they delete it! The government is "
            "terrified that ordinary people will learn the truth they have "
            "been covering up for decades. Wake up and spread the word now!"
        ),
    },
    {
        "id": "urdu-example",
        "label": "Try an Urdu example",
        "headline": "حکومت کا تعلیم اور صحت کے لیے نئے بجٹ کا اعلان",
        "text": (
            "حکومت نے اعلان کیا ہے کہ نئے بجٹ میں تعلیم اور صحت کے لیے مزید رقم "
            "مختص کی جائے گی۔ وزیر خزانہ نے قومی اسمبلی میں خطاب کرتے ہوئے کہا کہ "
            "عوام کو ریلیف دینا حکومت کی اولین ترجیح ہے اور مہنگائی پر قابو پانے "
            "کے لیے اقدامات کیے جا رہے ہیں۔ حکام کے مطابق نئے منصوبوں پر کام "
            "اگلے ماہ سے شروع ہو جائے گا اور صوبائی حکومتوں سے بھی مشاورت کی گئی ہے۔"
        ),
    },
]


def _configured_rate_limits(overrides: dict | None) -> dict:
    window = env_int("SIGNALLENS_RATE_WINDOW_SECONDS", 600,
                     minimum=10, maximum=86_400)
    limits = {
        "predict": (env_int("SIGNALLENS_PREDICT_LIMIT", 60), window),
        "predict_url": (env_int("SIGNALLENS_PREDICT_URL_LIMIT", 30), window),
        "deep_check": DEFAULT_RATE_LIMITS["deep_check"],
        "deep_status": DEFAULT_RATE_LIMITS["deep_status"],
        "verify_claims": DEFAULT_RATE_LIMITS["verify_claims"],
        "history": DEFAULT_RATE_LIMITS["history"],
        "feedback": DEFAULT_RATE_LIMITS["feedback"],
    }
    if overrides:
        for bucket, value in overrides.items():
            if bucket in limits:
                limit, win = value
                limits[bucket] = (max(1, int(limit)), max(1, int(win)))
    return limits


def _calibration_summary() -> dict | None:
    """Headline calibration numbers from reports/calibration.json."""
    try:
        report = json.loads(_CALIBRATION_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    summary = {"generated_at_utc": report.get("generated_at_utc"),
               "method": report.get("method")}
    for name, key in (("english_current_holdout", "current_holdout"),
                      ("english_legacy_test", "legacy_test")):
        section = (report.get("english") or {}).get(key)
        if section:
            summary[name] = {field: section.get(field) for field in (
                "samples", "accuracy_at_0_5", "brier_score",
                "expected_calibration_error", "mean_confidence")}
    for name in ("urdu", "punjabi"):
        section = (report.get(name) or {}).get("held_out")
        if section:
            summary[f"{name}_held_out"] = {
                field: section.get(field) for field in (
                    "samples", "accuracy_at_0_5", "brier_score",
                    "expected_calibration_error", "mean_confidence")}
    return summary


def _asset_version() -> str:
    """Cache-busting version for CSS/JS from file modification times.

    A changed app.js/style.css gets a new ?v= URL, so browsers never
    mix new JS with old HTML after an update.
    """
    root = Path(__file__).resolve().parent / "static"
    stamps = []
    for rel in ("js/app.js", "css/style.css"):
        try:
            stamps.append(str(int((root / rel).stat().st_mtime)))
        except OSError:
            stamps.append("0")
    return "-".join(stamps)

def create_app(predictor: NewsPredictor | None = None,
               evidence: bool = True, deep_runner=None,
               database: SignalLensDatabase | None = None,
               rate_limits: dict | None = None,
               transformer_scorer=None,
               knowledge_collector=None) -> Flask:
    if database is None:
        database = SignalLensDatabase()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024  # 1 MB request cap
    app.config["JSON_SORT_KEYS"] = False
    # Behind Render's proxy every visitor would otherwise share one
    # remote_addr and one rate-limit bucket.  Only trust forwarded
    # headers when the operator says a proxy is really in front —
    # trusting them on a directly-exposed server lets clients spoof
    # their IP and dodge the limiter.
    if os.environ.get("SIGNALLENS_TRUST_PROXY", "").strip() == "1":
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)

    limits = _configured_rate_limits(rate_limits)
    limiter = SlidingWindowLimiter()
    app.config["SIGNALLENS_RATE_LIMITS"] = limits
    deep_jobs = DeepCheckJobStore()
    app.config["SIGNALLENS_DEEP_JOBS"] = deep_jobs

    def rate_limited(bucket: str):
        """None if allowed, else a ready 429 JSON response."""
        limit, window = limits[bucket]
        decision = limiter.check(
            f"{bucket}:{request.remote_addr or 'unknown'}", limit, window)
        g.rate_limit = decision
        if decision.allowed:
            return None
        response = jsonify(
            error="Too many checks from this connection. "
                  f"Wait about {decision.retry_after_seconds} seconds, "
                  "then try again.",
            code="rate_limited",
            retry_after_seconds=decision.retry_after_seconds)
        response.status_code = 429
        response.headers["Retry-After"] = str(decision.retry_after_seconds)
        return response

    def _production_mode() -> bool:
        return (os.environ.get("SIGNALLENS_ENV", "").strip().lower()
                in {"production", "prod"}
                or os.environ.get("RENDER", "").strip().lower()
                in {"1", "true", "yes"})

    def _history_readable() -> bool:
        """Saved-history read guard.

        Local use stays easy.  In production, reads are private by
        default: the operator must either explicitly opt in with
        SIGNALLENS_PUBLIC_HISTORY=1 or send the private admin token
        in the X-SignalLens-Admin-Token header.  Placeholder/short
        tokens never work, and comparison is constant-time.
        """
        if not _production_mode():
            return True
        if os.environ.get("SIGNALLENS_PUBLIC_HISTORY", "").strip() == "1":
            return True
        expected = os.environ.get("SIGNALLENS_ADMIN_TOKEN", "").strip()
        supplied = request.headers.get(
            "X-SignalLens-Admin-Token", "").strip()
        return bool(
            len(expected) >= 16
            and not is_placeholder_value(expected)
            and supplied
            and hmac.compare_digest(supplied, expected))

    def _history_private_response():
        return jsonify(
            error=("Saved history is private on this server. "
                   "The normal check still works."),
            code="history_private"), 403

    model_error: str | None = None
    if predictor is None:
        try:
            predictor = NewsPredictor()
        except ModelNotReadyError as exc:
            model_error = str(exc)

    # ------------------------------------------------------------------
    @app.before_request
    def start_request_log():
        incoming = request.headers.get("X-Request-ID", "")
        g.request_id = (incoming if _REQUEST_ID_RE.match(incoming)
                        else uuid.uuid4().hex[:16])
        g.request_started = time.monotonic()

    @app.after_request
    def add_security_headers(response):
        response.headers["Content-Security-Policy"] = \
            CONTENT_SECURITY_POLICY
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = \
            "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=(), payment=()")
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["X-Permitted-Cross-Domain-Policies"] = "none"
        # HSTS only over HTTPS (or when forced): sending it from a
        # plain-http localhost run would be meaningless, and pinning a
        # dev hostname to HTTPS can lock the developer out.
        if request.is_secure or os.environ.get(
                "SIGNALLENS_HSTS", "").strip() == "1":
            response.headers["Strict-Transport-Security"] = (
                "max-age=31536000; includeSubDomains")
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        elif request.path == "/":
            # The page must never be served from a stale browser cache:
            # old HTML + new JS (or the reverse) breaks result
            # rendering.  Static assets carry a ?v= version below.
            response.headers["Cache-Control"] = "no-cache"
        elif request.path.startswith("/static/"):
            response.headers["Cache-Control"] = (
                "public, max-age=31536000, immutable")
        decision = getattr(g, "rate_limit", None)
        if decision is not None:
            response.headers["X-RateLimit-Limit"] = str(decision.limit)
            response.headers["X-RateLimit-Remaining"] = \
                str(decision.remaining)
            response.headers["X-RateLimit-Reset"] = \
                str(decision.reset_seconds)
        response.headers["X-Request-ID"] = getattr(g, "request_id", "")
        _log_request(response)
        return response

    def _log_request(response):
        """One structured JSON line per request; never content/secrets.

        Path only (no query string), client IP as a short hash, and no
        headline/text/URL/key material of any kind.
        """
        try:
            duration_ms = round(
                (time.monotonic() - g.request_started) * 1000, 1)
        except AttributeError:
            duration_ms = None
        client = request.remote_addr or "unknown"
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": "http_request",
            "request_id": getattr(g, "request_id", None),
            "method": request.method,
            "path": request.path,
            "status": response.status_code,
            "duration_ms": duration_ms,
            "client_hash": hashlib.sha256(
                client.encode("utf-8")).hexdigest()[:12],
        }
        level = (logging.WARNING if response.status_code >= 500
                 else logging.INFO)
        logger.log(level, "%s", json.dumps(record, separators=(",", ":")))

    @app.errorhandler(HTTPException)
    def handle_http_error(error: HTTPException):
        if request.path.startswith("/api/"):
            return jsonify(error=error.description,
                           code="http_error"), error.code
        return error

    # ------------------------------------------------------------------
    @app.get("/")
    def index():
        metrics = predictor.metrics if predictor else {}
        return render_template(
            "index.html",
            examples=EXAMPLES,
            metrics=metrics,
            model_error=model_error,
            asset_version=_asset_version(),
        )

    @app.get("/api/health")
    def health():
        return jsonify(
            status="ok" if predictor else "model_not_ready",
            model_loaded=predictor is not None,
            model_name=(predictor.metrics.get("best_model") if predictor else None),
            languages=([lang["code"] for lang in predictor.language_summaries()]
                       if predictor else []),
            evidence_search=evidence,
            deep_check={**deep_check_status(),
                        "async_jobs": True,
                        "job_ttl_seconds": job_ttl_seconds()},
            transformer=transformer_status(),
            storage={**database.status(),
                     "history_readable": _history_readable(),
                     "history_public_opt_in": (
                         os.environ.get(
                             "SIGNALLENS_PUBLIC_HISTORY", "").strip()
                         == "1")},
            error=model_error,
        ), (200 if predictor else 503)

    @app.get("/api/model")
    def model_info():
        if predictor is None:
            return jsonify(error=model_error), 503
        return jsonify(predictor.metrics)

    # Storage endpoints share the same per-IP limiter as Fast Check.

    def _attach_storage(result, *, input_type, headline, text,
                        source=None):
        """Save when MongoDB is on; response stays backward compatible."""
        analysis_id = database.save_analysis(
            input_type=input_type, headline=headline, text=text,
            result=result, evidence=result.get("evidence"),
            source=source,
            claim_verification=result.get("claim_verification"))
        result["analysis_id"] = analysis_id
        result["storage"] = {
            "saved": analysis_id is not None,
            "configured": database.configured,
        }
        return result

    @app.get("/api/languages")
    def languages():
        if predictor is None:
            return jsonify(error=model_error), 503
        return jsonify(languages=[
            {"code": lang["code"], "name": lang["language"],
             "script": lang["script"]}
            for lang in predictor.language_summaries()])

    @app.get("/api/model-performance")
    def model_performance():
        if predictor is None:
            return jsonify(error=model_error), 503
        return jsonify(
            languages=predictor.language_summaries(),
            calibration=_calibration_summary(),
            note="Held-out test scores, not a real-world guarantee; "
                 "no checker can promise 100%. Calibration (Brier/ECE) "
                 "is measured on unseen holdouts; see PHASE2_GUIDE.md.")

    @app.get("/api/history")
    def history():
        limited = rate_limited("history")
        if limited is not None:
            return limited
        if not _history_readable():
            return _history_private_response()
        try:
            page = int(request.args.get("page", "1"))
            page_size = int(request.args.get("page_size", "10"))
        except ValueError:
            return jsonify(error="page and page_size must be numbers."), 400
        if page < 1 or page_size < 1:
            return jsonify(error="page and page_size must be positive."), 400
        return jsonify(database.history(page=page, page_size=page_size))

    @app.get("/api/analysis/<analysis_id>")
    def analysis_detail(analysis_id):
        if not valid_id(analysis_id):
            return jsonify(error="Invalid analysis id."), 400
        limited = rate_limited("history")
        if limited is not None:
            return limited
        if not _history_readable():
            return _history_private_response()
        if not database.configured:
            return jsonify(error="MongoDB storage is not configured "
                                 "on this server.",
                           code="storage_not_configured"), 503
        doc = database.get_analysis(analysis_id)
        if doc is None:
            return jsonify(error="Analysis not found."), 404
        return jsonify(doc)

    @app.post("/api/analysis/<analysis_id>/feedback")
    def analysis_feedback(analysis_id):
        if not valid_id(analysis_id):
            return jsonify(error="Invalid analysis id."), 400
        limited = rate_limited("feedback")
        if limited is not None:
            return limited
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Send JSON with 'corrected_status'."), 400
        corrected = payload.get("corrected_status")
        comments = payload.get("comments") or ""
        helpful = payload.get("helpful")
        if not isinstance(corrected, str) or not isinstance(comments, str):
            return jsonify(error="Invalid feedback fields."), 400
        if len(comments) > 500:
            return jsonify(error="Comment is too long "
                                 "(maximum 500 characters)."), 400
        if helpful is not None and not isinstance(helpful, bool):
            return jsonify(error="'helpful' must be true or false."), 400
        if not database.configured:
            return jsonify(error="MongoDB storage is not configured "
                                 "on this server.",
                           code="storage_not_configured"), 503
        feedback_id = database.add_feedback(
            analysis_id, corrected, comments, helpful)
        if feedback_id is None:
            return jsonify(error="Could not save feedback. Check the "
                                 "analysis id and corrected_status."), 400
        return jsonify(feedback_id=feedback_id, saved=True), 201

    def _string_field(payload: dict, field: str):
        """Strict text field: str or absent/null only, no coercion.

        Coercing numbers/objects with str() would silently check text
        the user never wrote; reject it with a clear 400 instead.
        Returns (value, error_response).
        """
        value = payload.get(field)
        if value is None:
            return "", None
        if not isinstance(value, str):
            return "", (jsonify(
                error=f"'{field}' must be text.", code="invalid_input"), 400)
        if "\x00" in value:
            return "", (jsonify(
                error=f"'{field}' contains invalid characters.",
                code="invalid_input"), 400)
        return value.strip(), None

    def _evidence_flag(payload: dict):
        value = payload.get("evidence", True)
        if not isinstance(value, bool):
            return None, (jsonify(
                error="'evidence' must be true or false.",
                code="invalid_input"), 400)
        return value, None

    def _claims_flag(payload: dict):
        value = payload.get("claims", True)
        if not isinstance(value, bool):
            return None, (jsonify(
                error="'claims' must be true or false.",
                code="invalid_input"), 400)
        return value, None

    def _run_claims(headline, text, result, content_type="article",
                    source=None):
        # Reuse this module's search_evidence so tests can mock it
        # and the evidence cache/rate respect is shared.
        return verify_claims(
            headline, text,
            language_code=result["language"]["code"],
            content_type=content_type, source=source,
            search_fn=search_evidence)

    @app.post("/api/verify-claims")
    def verify_claims_route():
        """Claim-by-claim verification only (no ML verdict)."""
        if predictor is None:
            return jsonify(error=model_error), 503
        limited = rate_limited("verify_claims")
        if limited is not None:
            return limited
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Send JSON with 'headline' and/or 'text'."), 400
        headline, error = _string_field(payload, "headline")
        if error is not None:
            return error
        text, error = _string_field(payload, "text")
        if error is not None:
            return error
        if len(headline) > MAX_HEADLINE_CHARS or len(text) > MAX_TEXT_CHARS:
            return jsonify(error="Input is too long."), 400
        if len(headline) + len(text) < MIN_TOTAL_CHARS:
            return jsonify(
                error="Please paste a fuller headline or article "
                      f"(at least {MIN_TOTAL_CHARS} characters)."), 400
        try:
            result = predictor.predict(headline, text)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        report = _run_claims(headline, text, result) if evidence else {
            "state": "unavailable",
            "overall_status": "VERIFICATION UNAVAILABLE",
            "summary": "Evidence search is switched off on this server.",
            "claims": [], "claim_count": 0, "status_counts": {}}
        report["language"] = result["language"]
        return jsonify(report)

    @app.post("/api/predict")
    def predict():
        if predictor is None:
            return jsonify(error=model_error), 503
        limited = rate_limited("predict")
        if limited is not None:
            return limited

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Send JSON with 'headline' and/or 'text'."), 400

        headline, error = _string_field(payload, "headline")
        if error is not None:
            return error
        text, error = _string_field(payload, "text")
        if error is not None:
            return error
        want_evidence, error = _evidence_flag(payload)
        if error is not None:
            return error
        want_claims, error = _claims_flag(payload)
        if error is not None:
            return error

        if len(headline) > MAX_HEADLINE_CHARS:
            return jsonify(
                error=f"Headline is too long (maximum {MAX_HEADLINE_CHARS} characters)."
            ), 400
        if len(text) > MAX_TEXT_CHARS:
            return jsonify(
                error=f"Article is too long (maximum {MAX_TEXT_CHARS:,} characters)."
            ), 400
        if len(headline) + len(text) < MIN_TOTAL_CHARS:
            return jsonify(
                error=(
                    "Please paste a fuller headline or article "
                    f"(at least {MIN_TOTAL_CHARS} characters) for a reliable check."
                )
            ), 400

        try:
            result = predictor.predict(headline, text)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        if evidence and want_evidence:
            result["evidence"] = search_evidence(
                headline, text,
                language_code=result["language"]["code"])
            if want_claims:
                result["claim_verification"] = _run_claims(
                    headline, text, result)
        # Evidence-first headline; ML probability itself is unchanged.
        result["overall"] = build_overall(result, result.get("evidence"))
        _attach_storage(result, input_type="text",
                        headline=headline, text=text)
        return jsonify(result)

    @app.post("/api/predict-url")
    def predict_url():
        if predictor is None:
            return jsonify(error=model_error), 503
        limited = rate_limited("predict_url")
        if limited is not None:
            return limited

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Send JSON with a 'url' field."), 400
        url, error = _string_field(payload, "url")
        if error is not None:
            return error
        want_evidence, error = _evidence_flag(payload)
        if error is not None:
            return error
        want_claims, error = _claims_flag(payload)
        if error is not None:
            return error
        if not url:
            return jsonify(
                error="Paste a YouTube, X or news-article link first."
            ), 400
        if len(url) > MAX_URL_CHARS or any(
                ord(char) < 32 for char in url):
            return jsonify(
                error="That link is too long or contains invalid "
                      "characters. Paste one clean link.",
                code="invalid_input"), 400

        try:
            extracted = extract_from_url(url)
        except LinkExtractionError as exc:
            return jsonify(error=str(exc)), 422

        if extracted.word_count < 25:
            return jsonify(
                error=(
                    "That link contains too little text to check reliably "
                    f"({extracted.word_count} words found). Copy the full "
                    "post or article text and use the Text tab instead."
                )
            ), 422

        try:
            # An X "title" is only author metadata, not a headline, so it
            # must not be fed to the model as if it were news text.
            headline = "" if extracted.source_type == "x" else extracted.title
            result = predictor.predict(
                headline[:MAX_HEADLINE_CHARS], extracted.text,
                content_type=extracted.content_type,
            )
        except ValueError as exc:
            return jsonify(error=str(exc)), 422

        # Source-domain context, shown openly and never blended into
        # the text model's probabilities.
        trust = source_trust(extracted.url)
        if trust["known_outlet"] and result["leaning"] == "FAKE":
            result["warnings"].append(
                f"Note: this link is from {trust['known_outlet']}, an "
                "established outlet, but the writing style scored "
                "fake-leaning. The model judges style, not facts — "
                "verify the claim before deciding."
            )
        if evidence and want_evidence:
            # YouTube: search from the video title + key spoken terms.
            # X: the title is author metadata, so search the post text.
            result["evidence"] = search_evidence(
                "" if extracted.source_type == "x" else extracted.title,
                extracted.text,
                language_code=result["language"]["code"],
                content_type=extracted.content_type)
        dates = date_context(extracted.published_at, extracted.title,
                             extracted.text)
        if dates["old_news_warning"]:
            result["warnings"].append(dates["old_news_warning"])
        result["source"] = {
            "type": extracted.source_type,
            "title": _screen_safe(extracted.title) or "Source",
            "author": _screen_safe(extracted.author),
            "publisher": _screen_safe(extracted.publisher),
            "published_at": dates["published_at"],
            "modified_at": extracted.modified_at or None,
            "age_days": dates["age_days"],
            "is_old": dates["is_old"],
            "breaking_language": dates["breaking_language"],
            "old_news_warning": dates["old_news_warning"],
            "url": extracted.url,
            "extracted_word_count": extracted.word_count,
            "preview": _screen_safe(extracted.text[:280]),
            "note": _screen_safe(extracted.note),
            "content_type": extracted.content_type,
            "trust": trust,
        }
        if evidence and want_evidence and want_claims:
            result["claim_verification"] = _run_claims(
                headline, extracted.text, result,
                content_type=extracted.content_type,
                source=result["source"])
        result["overall"] = build_overall(result, result.get("evidence"))
        _attach_storage(result, input_type="url", headline=headline,
                        text=extracted.text, source=result["source"])
        return jsonify(result)


    # Deep Check is expensive (twelve LLM agent turns): same shared
    # limiter, tightest bucket (3 per 10 minutes by default).

    @app.post("/api/deep-check")
    def deep_check():
        if predictor is None:
            return jsonify(error=model_error), 503
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(
                error="Send JSON with 'headline'/'text' or a 'url'."), 400
        limited = rate_limited("deep_check")
        if limited is not None:
            return limited

        url, error = _string_field(payload, "url")
        if error is not None:
            return error
        if len(url) > MAX_URL_CHARS:
            return jsonify(error="That link is too long.",
                           code="invalid_input"), 400
        source = None
        content_type = "article"
        if url:
            try:
                extracted = extract_from_url(url)
            except LinkExtractionError as exc:
                return jsonify(error=str(exc)), 422
            if extracted.word_count < 25:
                return jsonify(
                    error="That link contains too little text for a "
                          "Deep Check. Paste the full text instead."), 422
            headline = "" if extracted.source_type == "x" else extracted.title
            headline = headline[:MAX_HEADLINE_CHARS]
            text = extracted.text
            content_type = extracted.content_type
            trust = source_trust(extracted.url)
            dates = date_context(extracted.published_at,
                                 extracted.title, extracted.text)
            source = {"type": extracted.source_type,
                      "title": _screen_safe(extracted.title),
                      "author": _screen_safe(extracted.author),
                      "publisher": _screen_safe(extracted.publisher),
                      "published_at": dates["published_at"],
                      "modified_at": extracted.modified_at or None,
                      "age_days": dates["age_days"],
                      "is_old": dates["is_old"],
                      "old_news_warning": dates["old_news_warning"],
                      "url": extracted.url,
                      "note": _screen_safe(extracted.note),
                      "trust": trust}
        else:
            headline, error = _string_field(payload, "headline")
            if error is not None:
                return error
            text, error = _string_field(payload, "text")
            if error is not None:
                return error
            if len(headline) > MAX_HEADLINE_CHARS:
                return jsonify(error="Headline is too long."), 400
            if len(text) > MAX_TEXT_CHARS:
                return jsonify(error="Article is too long."), 400
            if len(headline) + len(text) < MIN_TOTAL_CHARS:
                return jsonify(
                    error="Paste a fuller headline or article first."), 400

        try:
            result = predictor.predict(headline, text,
                                       content_type=content_type)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        evidence_result = search_evidence(
            headline, text, language_code=result["language"]["code"],
            content_type=content_type) if evidence else None
        claim_report = _run_claims(
            headline, text, result, content_type=content_type,
            source=source) if evidence else None
        requested_analysis_id = payload.get("analysis_id")
        async_requested = payload.get("async", False)
        if not isinstance(async_requested, bool):
            return jsonify(error="'async' must be true or false.",
                           code="invalid_input"), 400

        # Score/status first so ML + transformer are visible even
        # when CrewAI/provider setup blocks the agents.
        transformer_result = predict_transformer(
            headline, text,
            language_code=result["language"]["code"],
            scorer=transformer_scorer)
        overall = build_overall(result, evidence_result)
        # Knowledge Sources Agent collection, before CrewAI runs.
        # Failure is honest unavailable background, never a blocker.
        knowledge = None
        if evidence and result["language"]["code"] != "pa":
            try:
                collector = knowledge_collector
                if collector is None:
                    from src.knowledge_sources import collect_knowledge
                    collector = collect_knowledge
                knowledge = collector(
                    headline, text,
                    language_code=result["language"]["code"])
            except Exception:
                knowledge = {
                    "status": "unavailable", "items": [],
                    "sources_checked": [
                        "Wikipedia", "IMF", "Pakpedia",
                        "Urdu Wikipedia",
                        "HEC National Digital Library",
                        "UrduPoint", "ELIB.PK"],
                    "sources_with_results": [],
                    "source_statuses": [{
                        "source": name, "domains": domains,
                        "status": "unavailable",
                        "reason": "Knowledge source collection was "
                                  "unavailable.",
                        "items_found": 0,
                    } for name, domains in (
                        ("Wikipedia", ["en.wikipedia.org"]),
                        ("IMF", ["imf.org"]),
                        ("Pakpedia", ["pakpedia.pk"]),
                        ("Urdu Wikipedia", ["ur.wikipedia.org"]),
                        ("HEC National Digital Library",
                         ["digitallibrary.edu.pk", "hec.gov.pk"]),
                        ("UrduPoint", ["urdupoint.com"]),
                        ("ELIB.PK", ["elib.pk"]))],
                    "message": ("Knowledge source collection was "
                                "unavailable; ML and CrewAI "
                                "still ran.")}

        # Collection is already done at this point (ML, transformer,
        # evidence, claims, knowledge sources), so the log can be
        # shown honestly while the agents run in the background job.
        dataset_record = dataset_and_model_record(
            result, transformer_result)
        collection_log = build_collection_log(
            ml_result=result, transformer=transformer_result,
            evidence=evidence_result, knowledge=knowledge,
            dataset_record=dataset_record)

        def finish_deep_check() -> dict:
            """Run ML + evidence + CrewAI together in one envelope."""
            try:
                report = run_deep_check(
                    headline, text, result, evidence_result,
                    source=source, runner=deep_runner,
                    claim_verification=claim_report,
                    transformer_result=transformer_result,
                    transformer_scorer=transformer_scorer,
                    knowledge=knowledge)
            except DeepCheckUnavailable as exc:
                crewai = {
                    "status": ("refused" if exc.code ==
                               "language_not_searched" else "blocked"),
                    "agents": AGENT_ROLES, "code": exc.code,
                    "message": exc.message, "setup": exc.setup,
                }
                final_answer = fallback_final_answer(
                    overall, evidence_result, claim_report, crewai,
                    knowledge=knowledge,
                    collection_log=collection_log)
                combined = build_combined(
                    ml_result=result, evidence=evidence_result,
                    claims=claim_report,
                    transformer=transformer_result, crewai=crewai,
                    final_answer=final_answer, overall=overall,
                    knowledge=knowledge,
                    dataset_record=dataset_record)
                return {"ok": False, "status_code": 503, "payload": {
                    "error": exc.message, "code": exc.code,
                    "setup": exc.setup, "deep_check": False,
                    "combined": combined,
                    "collection_log": combined["collection_log"],
                    "display_verdict": combined["display_verdict"],
                    "final_answer": final_answer,
                    "one_final_answer": True,
                    "transformer": transformer_result,
                    "ml_result": combined["ml"],
                }}
            analysis_id = requested_analysis_id
            if not (isinstance(analysis_id, str)
                    and database.analysis_exists(analysis_id)):
                analysis_id = database.save_analysis(
                    input_type="url" if url else "text",
                    headline=headline, text=text, result=result,
                    evidence=evidence_result, source=source,
                    claim_verification=claim_report)
            deep_id = database.save_deep_check(
                analysis_id=analysis_id, report=report)
            report["analysis_id"] = analysis_id
            report["storage"] = {"saved": deep_id is not None,
                                 "configured": database.configured}
            crewai = {
                "status": "completed", "agents": AGENT_ROLES,
                "provider": report.get("provider"),
                "provider_label": report.get("provider_label"),
                "provider_model": report.get("model"),
                "provider_attempts": report.get("provider_attempts"),
                "fallback_used": report.get("fallback_used"),
                "message": ("CrewAI 12 agents completed together with "
                            "the ML result, transformer status, "
                            "evidence and claims."),
            }
            report["combined"] = build_combined(
                ml_result=result, evidence=evidence_result,
                claims=claim_report, transformer=transformer_result,
                crewai=crewai, final_answer=report["final_answer"],
                overall=overall, knowledge=knowledge,
                dataset_record=dataset_record)
            report["collection_log"] = \
                report["combined"]["collection_log"]
            report["final_answer"] = \
                report["combined"]["final_answer"]
            report["ml_result"] = report["combined"]["ml"]
            report["display_verdict"] = \
                report["combined"]["display_verdict"]
            return {"ok": True, "status_code": 200, "payload": report}

        if async_requested:
            job = deep_jobs.create(finish_deep_check, progress={
                "stage": "agents_checking",
                "stage_label": ("Data collected — CrewAI 12 agents "
                                "are checking it together."),
                "collection_log": collection_log,
            })
            job["status_url"] = f"/api/deep-check/{job['job_id']}"
            job["message"] = (
                "ML + CrewAI together started. TF-IDF, transformer, "
                "evidence, claims, knowledge sources and twelve agents are in one flow; "
                "one final answer will appear when ready.")
            return jsonify(job), 202
        outcome = finish_deep_check()
        return jsonify(outcome["payload"]), outcome["status_code"]

    @app.get("/api/deep-check/<job_id>")
    def deep_check_job(job_id):
        limited = rate_limited("deep_status")
        if limited is not None:
            return limited
        job = deep_jobs.public(job_id)
        if job is None:
            return jsonify(
                error=("Deep Check job not found or expired. "
                       "Run Deep Check again."),
                code="deep_check_job_expired"), 404
        return jsonify(job)

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="127.0.0.1", port=port, debug=debug,
            threaded=True)
