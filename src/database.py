"""Optional MongoDB persistence for SignalLens.

Design rules (see MONGODB_GUIDE.md):

- The app must run normally with no MongoDB configured, with the
  PyMongo package missing, or with MongoDB down.  Every public method
  degrades to ``None``/empty results instead of raising into a request.
- Connection details come only from the environment
  (``MONGODB_URI``, ``MONGODB_DATABASE``).  The URI is never logged,
  returned by an API, or written to disk.
- Privacy first: full submitted text is NOT stored by default.  We
  store metadata, a SHA-256 hash of the input, a short sanitised
  headline/title, the prediction, and evidence provenance (source
  name/URL/date).  Full text is stored only when the operator sets
  ``SIGNALLENS_STORE_FULL_TEXT=1``, and analyses carry a TTL
  ``expires_at`` (default 90 days, ``SIGNALLENS_RETENTION_DAYS``).
- Removed-script text (the language removed from scope, and Punjabi
  Gurmukhi script) is stripped before anything is stored, so it is
  never persisted or echoed back from the database.
- All queries are built from typed, validated values (ObjectId-like
  hex strings, bounded ints, allow-listed enums).  Raw user dicts are
  never used as query documents, which prevents NoSQL injection.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any

# Script ranges removed from the supported scope; never stored/echoed.
_REMOVED_SCRIPT_RE = re.compile("[\u0900-\u097f\ua8e0-\ua8ff\u0a00-\u0a7f]+")
_ID_RE = re.compile(r"^[0-9a-fA-F]{24}$")

COLLECTIONS = (
    "analyses", "claims", "evidence", "predictions",
    "verification_results", "deep_checks", "agent_logs", "feedback",
    # "users" is intentionally not created: SignalLens has no accounts.
    # If auth is ever added, store only password hashes there.
)

FEEDBACK_STATUSES = {
    "REAL", "FAKE", "UNCERTAIN", "SUPPORTED", "CONTRADICTED",
    "PARTLY SUPPORTED", "MISLEADING", "OUT OF CONTEXT",
    "MIXED EVIDENCE", "UNVERIFIED",
}

MAX_PAGE_SIZE = 50


def screen_safe(value: Any, limit: int = 300) -> str:
    """Strip removed-script text and cap length for storage/display."""
    text = " ".join(_REMOVED_SCRIPT_RE.sub(" ", str(value or "")).split())
    return text[:limit]


def valid_id(value: Any) -> str | None:
    """Return the id only if it is a 24-char hex ObjectId string."""
    if isinstance(value, str) and _ID_RE.match(value.strip()):
        return value.strip().lower()
    return None


def input_hash(headline: str, text: str) -> str:
    return hashlib.sha256(
        f"{headline}\n{text}".encode("utf-8", "ignore")).hexdigest()


def _env_bool(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}


def _retention_days() -> int:
    try:
        return min(max(int(os.environ.get(
            "SIGNALLENS_RETENTION_DAYS", "90")), 1), 3650)
    except ValueError:
        return 90


class SignalLensDatabase:
    """Thin, failure-tolerant wrapper around the MongoDB collections.

    ``client``/``db`` are injectable for tests (fake in-memory objects
    with the same small surface: ``db[name]`` collections supporting
    insert_one/insert_many/find/find_one/count_documents/create_index).
    """

    def __init__(self, uri: str | None = None,
                 database: str | None = None, client=None, db=None):
        self.uri = (uri if uri is not None
                    else os.environ.get("MONGODB_URI", "")).strip().strip("\"'")
        # Placeholder text copied from .env.example / the guide counts
        # as "not configured", not as a broken connection attempt.
        if ("<username>" in self.uri or "<password>" in self.uri
                or "<cluster>" in self.uri
                or self.uri.lower() in {
                    "paste-your-connection-string-here",
                    "paste-mongodb-uri-here",
                    "replace_with_your_mongodb_uri",
                    "replace-with-your-mongodb-uri"}):
            self.uri = ""
        self.database_name = (
            database or os.environ.get("MONGODB_DATABASE")
            or "signallens_db").strip() or "signallens_db"
        self.store_full_text = _env_bool("SIGNALLENS_STORE_FULL_TEXT")
        self.retention_days = _retention_days()
        self._client = client
        self._db = db
        self._indexes_ready = False
        self._status_cache: tuple[float, dict] | None = None
        if db is not None:
            self._ensure_indexes()

    # ------------------------------------------------------------------
    @property
    def configured(self) -> bool:
        return bool(self.uri) or self._db is not None

    @property
    def package_installed(self) -> bool:
        return importlib.util.find_spec("pymongo") is not None

    def _connect(self):
        """Return the database handle or None; never raises."""
        if self._db is not None:
            return self._db
        if not self.uri or not self.package_installed:
            return None
        try:
            from pymongo import MongoClient
            self._client = MongoClient(
                self.uri,
                serverSelectionTimeoutMS=3000,
                connectTimeoutMS=3000,
                socketTimeoutMS=5000,
                appname="signallens",
            )
            self._db = self._client[self.database_name]
            self._ensure_indexes()
            return self._db
        except Exception:
            self._db = None
            return None

    def _ensure_indexes(self) -> None:
        if self._indexes_ready or self._db is None:
            return
        try:
            db = self._db
            db["analyses"].create_index("created_at")
            db["analyses"].create_index(
                "expires_at", expireAfterSeconds=0)
            db["analyses"].create_index("input_hash")
            for name in ("claims", "evidence", "predictions",
                         "verification_results", "deep_checks",
                         "agent_logs", "feedback"):
                db[name].create_index("analysis_id")
                db[name].create_index("created_at")
            db["claims"].create_index("claim_id")
            db["evidence"].create_index("claim_id")
            db["evidence"].create_index("publication_date")
            db["agent_logs"].create_index(
                "expires_at", expireAfterSeconds=0)
            self._indexes_ready = True
        except Exception:
            # Index creation is best-effort; storage still works and a
            # later successful connect retries.
            pass

    def status(self) -> dict:
        """Health booleans only — never the URI or credentials."""
        now = time.time()
        if self._status_cache and now - self._status_cache[0] < 30:
            return dict(self._status_cache[1])
        connected = False
        db = self._connect()
        if db is not None:
            try:
                if self._client is not None:
                    self._client.admin.command("ping")
                connected = True
            except Exception:
                connected = False
        result = {
            "configured": self.configured,
            "package_installed": self.package_installed,
            "connected": connected,
            "database": self.database_name if self.configured else None,
            "store_full_text": self.store_full_text,
            "retention_days": self.retention_days,
        }
        self._status_cache = (now, result)
        return dict(result)

    # ------------------------------------------------------------------
    def _oid(self, value: str):
        """ObjectId when PyMongo is present, else the plain string."""
        try:
            from bson import ObjectId
            return ObjectId(value)
        except Exception:
            return value

    @staticmethod
    def _public(doc: dict | None) -> dict | None:
        if not doc:
            return None
        out = {}
        for key, value in doc.items():
            if key == "_id":
                out["id"] = str(value)
            elif isinstance(value, datetime):
                out[key] = value.isoformat()
            elif isinstance(value, list):
                out[key] = [SignalLensDatabase._public(v)
                            if isinstance(v, dict) else v for v in value]
            elif isinstance(value, dict):
                out[key] = SignalLensDatabase._public(value)
            else:
                out[key] = value
        return out

    # ------------------------------------------------------------------
    def save_analysis(self, *, input_type: str, headline: str, text: str,
                      result: dict, evidence: dict | None = None,
                      source: dict | None = None,
                      claim_verification: dict | None = None) -> str | None:
        """Persist one Fast Check; return analysis_id or None.

        Stores metadata + hash + prediction + evidence provenance.
        Full text only with the explicit env opt-in.
        """
        db = self._connect()
        if db is None:
            return None
        try:
            now = datetime.now(timezone.utc)
            language = result.get("language") or {}
            doc = {
                "input_type": input_type if input_type in
                {"text", "url"} else "text",
                "input_hash": input_hash(headline, text),
                "headline": screen_safe(headline, 300),
                "input_url": screen_safe((source or {}).get("url"), 2048)
                or None,
                "detected_language": screen_safe(language.get("name"), 40),
                "language_code": screen_safe(language.get("code"), 8),
                "extracted_title": screen_safe(
                    (source or {}).get("title"), 300) or None,
                "publisher": screen_safe(
                    (source or {}).get("publisher")
                    or ((source or {}).get("trust") or {}).get(
                        "known_outlet"), 120) or None,
                "publication_date": screen_safe(
                    (source or {}).get("published_at"), 40) or None,
                "word_count": (result.get("statistics") or {}).get(
                    "word_count"),
                "analysis_status": "completed",
                "created_at": now,
                "expires_at": now + timedelta(days=self.retention_days),
            }
            if self.store_full_text:
                doc["input_text"] = screen_safe(text, 30_000)
            inserted = db["analyses"].insert_one(doc)
            analysis_id = str(inserted.inserted_id)

            db["predictions"].insert_one({
                "analysis_id": analysis_id,
                "model_name": screen_safe(result.get("model_name"), 120),
                "model_version": screen_safe(
                    language.get("code"), 8),
                "predicted_class": screen_safe(
                    result.get("prediction"), 20),
                "verdict": screen_safe(result.get("verdict"), 60),
                "verdict_status": screen_safe(
                    result.get("verdict_status"), 20),
                "confidence": result.get("confidence"),
                "class_probabilities": result.get("probabilities") or {},
                "created_at": now,
            })

            evidence = evidence or {}
            claim_text = screen_safe(evidence.get("claim"), 300)
            claim_id = None
            if claim_text:
                claim_doc = {
                    "analysis_id": analysis_id,
                    "original_claim": claim_text,
                    "normalized_claim": claim_text.lower(),
                    "entities": [screen_safe(t, 80) for t in
                                 (evidence.get("query_terms") or [])[:12]],
                    "dates": [], "numbers": [],
                    "claim_type": "main_claim",
                    "verification_status": screen_safe(
                        evidence.get("state"), 40) or "unverified",
                    "created_at": now,
                }
                claim_id = str(db["claims"].insert_one(
                    claim_doc).inserted_id)
                db["claims"].update_one(
                    {"_id": self._oid(claim_id)},
                    {"$set": {"claim_id": claim_id}})

            evidence_ids = []
            for kind, matches in (
                    ("official", evidence.get("official_matches") or []),
                    ("trusted", evidence.get("trusted_matches") or []),
                    ("fact-check",
                     evidence.get("factcheck_matches") or [])):
                for match in matches[:10]:
                    if not isinstance(match, dict):
                        continue
                    ev_doc = {
                        "analysis_id": analysis_id,
                        "claim_id": claim_id,
                        "source_name": screen_safe(
                            match.get("source"), 120),
                        "source_url": screen_safe(match.get("url"), 2048),
                        "source_type": kind,
                        "publication_date": screen_safe(
                            match.get("published"), 60) or None,
                        "retrieved_at": now,
                        "relevant_passage": screen_safe(
                            match.get("title"), 300),
                        "evidence_type": (
                            "contradicting" if match.get("debunks_claim")
                            else "supporting" if kind == "trusted"
                            else "neutral"),
                        "relevance_score": match.get("relevance"),
                        "nli_result": None,
                        "created_at": now,
                    }
                    evidence_ids.append(str(db["evidence"].insert_one(
                        ev_doc).inserted_id))

            # Phase 4: per-claim records with their own evidence links.
            claim_verification = claim_verification or {}
            for claim in (claim_verification.get("claims") or [])[:6]:
                if not isinstance(claim, dict):
                    continue
                entities = claim.get("entities") or {}
                claim_doc = {
                    "analysis_id": analysis_id,
                    "claim_key": screen_safe(claim.get("claim_id"), 40),
                    "original_claim": screen_safe(claim.get("text"), 400),
                    "normalized_claim": screen_safe(
                        claim.get("text"), 400).lower(),
                    "language": screen_safe(claim.get("language"), 8),
                    "entities": [screen_safe(x, 80) for x in (
                        (entities.get("names") or [])
                        + (entities.get("organisations") or []))[:12]],
                    "locations": [screen_safe(x, 80) for x in
                                  (entities.get("locations") or [])[:6]],
                    "dates": [screen_safe(x, 40) for x in
                              (entities.get("dates") or [])[:6]],
                    "numbers": [screen_safe(x, 40) for x in
                                (entities.get("numbers") or [])[:8]],
                    "claim_type": "extracted_claim",
                    "verification_status": screen_safe(
                        claim.get("status"), 40) or "UNVERIFIED",
                    "explanation": screen_safe(
                        claim.get("explanation"), 600),
                    "independent_source_count": claim.get(
                        "independent_source_count"),
                    "created_at": now,
                }
                stored_claim_id = str(db["claims"].insert_one(
                    claim_doc).inserted_id)
                db["claims"].update_one(
                    {"_id": self._oid(stored_claim_id)},
                    {"$set": {"claim_id": stored_claim_id}})
                for evidence_type, key in (
                        ("supporting", "supporting_evidence"),
                        ("contradicting", "contradicting_evidence"),
                        ("fact-check", "factcheck_evidence")):
                    for match in (claim.get(key) or [])[:10]:
                        if not isinstance(match, dict):
                            continue
                        db["evidence"].insert_one({
                            "analysis_id": analysis_id,
                            "claim_id": stored_claim_id,
                            "claim_key": screen_safe(
                                claim.get("claim_id"), 40),
                            "source_name": screen_safe(
                                match.get("publisher"), 120),
                            "source_url": screen_safe(
                                match.get("url"), 2048),
                            "source_type": screen_safe(
                                match.get("source_type"), 40)
                            or evidence_type,
                            "publication_date": screen_safe(
                                match.get("published_at"), 60) or None,
                            "retrieved_at": now,
                            "relevant_passage": screen_safe(
                                match.get("title"), 300),
                            "evidence_type": evidence_type,
                            "factcheck_verdict": screen_safe(
                                match.get("factcheck_verdict"), 40) or None,
                            "syndication_group": match.get(
                                "syndication_group"),
                            "relevance_score": match.get("relevance"),
                            "nli_result": None,
                            "created_at": now,
                        })
            if claim_verification.get("claims"):
                db["verification_results"].insert_one({
                    "analysis_id": analysis_id,
                    "overall_status": screen_safe(
                        claim_verification.get("overall_status"), 40),
                    "supporting_evidence_ids": [],
                    "contradicting_evidence_ids": [],
                    "neutral_evidence_ids": [],
                    "explanation": screen_safe(
                        claim_verification.get("summary"), 600),
                    "limitations": screen_safe(
                        claim_verification.get("note"), 400),
                    "verified_at": now,
                    "created_at": now,
                    "source": "claim_verification",
                })

            db["verification_results"].insert_one({
                "analysis_id": analysis_id,
                "overall_status": screen_safe(
                    evidence.get("state"), 40) or "not_searched",
                "supporting_evidence_ids": evidence_ids,
                "contradicting_evidence_ids": [],
                "neutral_evidence_ids": [],
                "explanation": screen_safe(evidence.get("summary"), 600),
                "limitations": screen_safe(evidence.get("note"), 400),
                "verified_at": now,
                "created_at": now,
            })
            return analysis_id
        except Exception:
            return None

    def save_deep_check(self, *, analysis_id: str | None,
                        report: dict, started_at=None) -> str | None:
        """Persist a Deep Check report + per-agent logs."""
        db = self._connect()
        if db is None or not valid_id(analysis_id or ""):
            return None
        try:
            now = datetime.now(timezone.utc)
            doc = {
                "analysis_id": analysis_id,
                "execution_status": "completed",
                "agent_statuses": [
                    {"agent": screen_safe(s.get("agent"), 80),
                     "status": "completed"}
                    for s in (report.get("agent_steps") or [])[:12]
                    if isinstance(s, dict)],
                "gemini_model": screen_safe(report.get("model"), 120),
                "overall_status": screen_safe(report.get("status"), 40),
                "result_summary": screen_safe(
                    report.get("explanation"), 900),
                "citations": [screen_safe(u, 2048) for u in
                              (report.get("citations") or [])[:10]],
                "started_at": started_at or now,
                "completed_at": now,
                "error_code": None,
                "created_at": now,
            }
            deep_id = str(db["deep_checks"].insert_one(doc).inserted_id)
            for step in (report.get("agent_steps") or [])[:12]:
                if not isinstance(step, dict):
                    continue
                db["agent_logs"].insert_one({
                    "analysis_id": analysis_id,
                    "agent_name": screen_safe(step.get("agent"), 80),
                    "task_status": "completed",
                    "execution_time": None,
                    "output_summary": screen_safe(
                        step.get("summary"), 600),
                    "error_message": None,
                    "created_at": now,
                    "expires_at": now + timedelta(
                        days=self.retention_days),
                })
            db["verification_results"].insert_one({
                "analysis_id": analysis_id,
                "overall_status": screen_safe(report.get("status"), 40),
                "supporting_evidence_ids": [],
                "contradicting_evidence_ids": [],
                "neutral_evidence_ids": [],
                "explanation": screen_safe(
                    report.get("explanation"), 900),
                "limitations": " ".join(
                    screen_safe(x, 200) for x in
                    (report.get("limitations") or [])[:4]),
                "verified_at": now,
                "created_at": now,
                "source": "deep_check",
            })
            return deep_id
        except Exception:
            return None

    # ------------------------------------------------------------------
    def history(self, page: int = 1, page_size: int = 10) -> dict:
        """Paginated analysis summaries (newest first)."""
        page = max(1, int(page))
        page_size = min(max(1, int(page_size)), MAX_PAGE_SIZE)
        empty = {"items": [], "page": page, "page_size": page_size,
                 "total": 0, "storage": self.status()}
        db = self._connect()
        if db is None:
            return empty
        try:
            total = db["analyses"].count_documents({})
            cursor = (db["analyses"].find({})
                      .sort("created_at", -1)
                      .skip((page - 1) * page_size)
                      .limit(page_size))
            items = []
            for doc in cursor:
                item = self._public(doc)
                item.pop("input_text", None)
                item.pop("input_hash", None)
                items.append(item)
            return {"items": items, "page": page,
                    "page_size": page_size, "total": total,
                    "storage": self.status()}
        except Exception:
            return empty

    def get_analysis(self, analysis_id: str) -> dict | None:
        if not valid_id(analysis_id):
            return None
        db = self._connect()
        if db is None:
            return None
        try:
            doc = db["analyses"].find_one(
                {"_id": self._oid(analysis_id)})
            if not doc:
                # Fakes/tests may store string ids.
                doc = db["analyses"].find_one({"_id": analysis_id})
            if not doc:
                return None
            out = self._public(doc)
            out.pop("input_text", None)
            out.pop("input_hash", None)
            for name in ("claims", "evidence", "predictions",
                         "verification_results", "deep_checks",
                         "feedback"):
                rows = db[name].find({"analysis_id": analysis_id})
                out[name] = [self._public(r) for r in rows]
            return out
        except Exception:
            return None

    def analysis_exists(self, analysis_id: str) -> bool:
        return self.get_analysis(analysis_id) is not None

    def add_feedback(self, analysis_id: str, corrected_status: str,
                     comments: str = "", helpful=None) -> str | None:
        if not valid_id(analysis_id):
            return None
        status = str(corrected_status or "").strip().upper()
        if status not in FEEDBACK_STATUSES:
            return None
        db = self._connect()
        if db is None:
            return None
        try:
            if not self.analysis_exists(analysis_id):
                return None
            doc = {
                "analysis_id": analysis_id,
                "user_feedback": ("helpful" if helpful is True else
                                  "not_helpful" if helpful is False
                                  else None),
                "corrected_status": status,
                "comments": screen_safe(comments, 500),
                "created_at": datetime.now(timezone.utc),
            }
            return str(db["feedback"].insert_one(doc).inserted_id)
        except Exception:
            return None


def database_from_env() -> SignalLensDatabase:
    return SignalLensDatabase()
