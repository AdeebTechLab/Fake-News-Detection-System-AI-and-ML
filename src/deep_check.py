"""Optional CrewAI Deep Check, grounded in SignalLens' own tools.

The normal SignalLens check needs no API key: TF-IDF/Logistic Regression
judges writing style and ``src.evidence`` searches official
government/institution websites, trusted outlets on different
websites, and fact-checkers live.  Deep Check is an *optional* second
pass.  Nine CrewAI agents with different jobs (extraction, dataset &
model, claims, official sources, external websites, fact-checks,
dates/old news, contradictions, final editor) review that
already-retrieved material together and produce ONE final answer —
the user never sees nine separate agent answers.  Agents get no
browsing tool of their own and may cite only the
source links SignalLens already retrieved, so they cannot invent
evidence.  Their verdict stays separate from the ML probability, and
"no matching report found" is never treated as proof of fake news.

CrewAI and a Gemini key are both optional.  If either is missing the
app still runs and Deep Check returns a clear setup message.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import threading
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

from src.claims import STRICT_EDITOR_RULES, entities_dates_numbers, \
    two_sentences
from src.evidence import classify_source, dedupe_sources, extract_claim
from src.transformer_inference import predict_transformer, transformer_status

# Nine agents, nine different jobs, one final answer.  Only the
# Final Editor's validated JSON reaches the user; the other agents'
# work is internal context for the next agent, never shown as
# separate repeated answers.
AGENT_ROLES = [
    {"name": "News Extraction Agent",
     "job": "Confirm headline, language, source type and extraction "
            "limits of the submitted news."},
    {"name": "Dataset and Model Agent",
     "job": "Pick the correct language dataset/model record, report "
            "the TF-IDF and transformer pattern scores exactly as "
            "given, and flag disagreement. Pattern scores only."},
    {"name": "Claim Extraction Agent",
     "job": "Split the text into individual factual claims, "
            "separating facts from opinion."},
    {"name": "Official Source Agent",
     "job": "Judge claims first against retrieved official "
            "government/institution sources."},
    {"name": "External Website Research Agent",
     "job": "Judge claims against retrieved trusted news reports "
            "from different websites; copied reports count once."},
    {"name": "Fact-Checking Agent",
     "job": "Read retrieved fact-checks by their own verdict "
            "wording: debunk, qualify, or support."},
    {"name": "Date and Old News Agent",
     "job": "Check publication dates; an old event presented as "
            "new is OUT OF CONTEXT."},
    {"name": "Contradiction and Mixed Evidence Agent",
     "job": "Compare supporting vs contradicting evidence claim by "
            "claim and name every real contradiction."},
    {"name": "Final Editor Agent",
     "job": "Write the single final answer JSON from all agent work "
            "and retrieved evidence only."},
]
AGENT_NAMES = [role["name"] for role in AGENT_ROLES]

STATUSES = {
    "SUPPORTED", "CONTRADICTED", "PARTLY SUPPORTED", "MISLEADING",
    "OUT OF CONTEXT", "MIXED EVIDENCE", "UNVERIFIED",
    "VERIFICATION UNAVAILABLE",
}

DEFAULT_MODEL = "gemini/gemini-3.5-flash-lite"
MAX_INPUT_CHARS = 6_000
MAX_CLAIMS = 6
MAX_CITATIONS = 8

# Removed-script ranges: never send to the LLM, never echo on screen.
_REMOVED_SCRIPT_RE = re.compile("[\u0900-\u097f\ua8e0-\ua8ff\u0a00-\u0a7f]+")
_URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+")

_run_lock = threading.Lock()


class DeepCheckUnavailable(Exception):
    """Deep Check cannot run; carries a safe, user-facing setup message."""

    def __init__(self, code: str, message: str, setup: list[str] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.setup = setup or []


def _screen_safe(value) -> str:
    return " ".join(_REMOVED_SCRIPT_RE.sub(" ", str(value or "")).split())


_PLACEHOLDER_KEYS = {
    "paste-key-here", "paste-your-real-key-here", "your-api-key",
    "your_api_key", "api-key-here", "gemini-api-key", "changeme",
    "placeholder", "none", "null", "your_private_key_here",
    "your-private-key-here", "paste-gemini-key-here",
}


def _api_key() -> str:
    """Gemini key from the environment only.

    Placeholder text copied from the guide (``paste-key-here``) counts
    as *no key*, so the user gets the clear setup message instead of
    a confusing Gemini authentication error.
    """
    key = (os.environ.get("GEMINI_API_KEY")
           or os.environ.get("GOOGLE_API_KEY") or "").strip().strip('"\'')
    if key.lower() in _PLACEHOLDER_KEYS or len(key) < 10:
        return ""
    return key


def _model_name() -> str:
    model = (os.environ.get("SIGNALLENS_GEMINI_MODEL")
             or DEFAULT_MODEL).strip()
    if not re.fullmatch(r"[A-Za-z0-9._/-]+", model):
        return DEFAULT_MODEL
    if "/" not in model:  # bare "gemini-..." name from the guide
        model = "gemini/" + model
    return model


def _classify_crew_error(exc: Exception) -> DeepCheckUnavailable:
    """Map a CrewAI/Gemini failure to a clear, safe user message.

    The raw provider error is never echoed (it can contain request
    details); only the category and the fix are shown.  The normal
    SignalLens result always still stands.
    """
    detail = str(exc).lower()
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None)
    tail = " The normal result above still stands."
    if (status in (401, 403) or "api key not valid" in detail
            or "api_key_invalid" in detail or "invalid api key" in detail
            or "permission denied" in detail
            or "unauthenticated" in detail):
        return DeepCheckUnavailable(
            "gemini_key_invalid",
            "Gemini rejected the API key. The key may be wrong, "
            "deleted, or restricted." + tail,
            ["Create a fresh key in Google AI Studio.",
             "Put the new key in the project .env file "
             "(GEMINI_API_KEY=... beside app.py) or set "
             "$env:GEMINI_API_KEY in PowerShell -- never paste it "
             "in chat or GitHub -- then restart SignalLens."])
    if (status == 429 or "429" in detail or "quota" in detail
            or "resource_exhausted" in detail
            or "resource exhausted" in detail
            or "rate limit" in detail or "too many requests" in detail):
        return DeepCheckUnavailable(
            "gemini_quota",
            "Gemini quota/rate limit reached. Deep Check uses six "
            "agent turns, so free quota finishes quickly." + tail,
            ["Wait a few minutes and run Deep Check once more.",
             "Check quota in Google AI Studio if it keeps failing."])
    if (status == 404 or "not found" in detail and "model" in detail
            or "model" in detail and "not supported" in detail
            or "unknown model" in detail):
        return DeepCheckUnavailable(
            "gemini_model_unavailable",
            f"Gemini model '{_model_name()}' is not available for "
            "this key. Google may have renamed or retired it." + tail,
            ["Remove SIGNALLENS_GEMINI_MODEL to use the default, or "
             "set it to a current model, e.g. "
             "$env:SIGNALLENS_GEMINI_MODEL = \"gemini/<model-name>\".",
             "Restart SignalLens after changing it."])
    if ("timed out" in detail or "timeout" in detail
            or "connection" in detail or "network" in detail
            or "getaddrinfo" in detail or "temporarily unavailable" in detail):
        return DeepCheckUnavailable(
            "gemini_network",
            "Deep Check could not reach Gemini (network/timeout). "
            "Check the internet connection and try again." + tail)
    if "safety" in detail or "blocked" in detail and "content" in detail:
        return DeepCheckUnavailable(
            "gemini_blocked",
            "Gemini blocked this Deep Check request on safety "
            "grounds, so no agent verdict was produced." + tail)
    return DeepCheckUnavailable(
        "crew_failed",
        "Deep Check could not finish. Check the Gemini key, quota "
        "and internet connection, then try again." + tail)


def deep_check_status() -> dict:
    """Setup state for health/UI.  Never exposes the key itself."""
    package = importlib.util.find_spec("crewai") is not None
    key = bool(_api_key())
    python_ok = (3, 10) <= sys.version_info[:2] < (3, 14)
    return {
        "available": bool(package and key),
        "crewai_installed": package,
        "gemini_key_set": key,
        "python_supported": python_ok,
        "model": _model_name(),
        "transformer": transformer_status(),
        "agents": AGENT_ROLES,
        "one_final_answer": True,
        "together_flow": ("Official sources + trusted websites + "
                          "fact-checkers + TF-IDF/transformer pattern "
                          "scores + claim-by-claim check -> nine "
                          "specialist CrewAI agents -> one final "
                          "answer"),
    }


def _require_setup() -> str:
    status = deep_check_status()
    if not status["crewai_installed"]:
        raise DeepCheckUnavailable(
            "crewai_not_installed",
            "Deep Check is optional and CrewAI is not installed yet. "
            "The normal check above already works without it.",
            ["Use Python 3.12 or 3.13 for Deep Check "
             "(CrewAI does not support Python 3.14 yet).",
             "pip install -r requirements-crewai.txt",
             "Set GEMINI_API_KEY in the project .env file (beside "
             "app.py) or in PowerShell, then restart SignalLens. "
             "See CREWAI_GUIDE.md."])
    if not status["gemini_key_set"]:
        raise DeepCheckUnavailable(
            "gemini_key_missing",
            "Deep Check needs a Gemini API key. The normal check above "
            "already works without one.",
            ["Get a free key from Google AI Studio.",
             "Add GEMINI_API_KEY with your key to the .env file "
             "beside app.py in the fake-news-detector folder "
             "(exact name .env, not .env.txt), or set it in "
             "PowerShell. Never paste the key in chat or GitHub.",
             "Restart SignalLens and try Deep Check again. "
             "See CREWAI_GUIDE.md."])
    return _api_key()


# ----------------------------------------------------------------------
# Deterministic context: everything the agents are allowed to use.
def _clean_transformer(value) -> dict:
    """Whitelist transformer score fields for agents/UI (no paths)."""
    value = value if isinstance(value, dict) else {}
    def pct(key):
        try:
            return round(float(value[key]), 1) if value.get(key) is not None else None
        except (TypeError, ValueError):
            return None
    return {
        "available": bool(value.get("available")),
        "state": _screen_safe(value.get("state")) or "unavailable",
        "message": _screen_safe(value.get("message"))[:300],
        "model": _screen_safe(value.get("model"))[:120] or None,
        "parameter_count": value.get("parameter_count")
            if isinstance(value.get("parameter_count"), int) else None,
        "leaning": value.get("leaning") if value.get("leaning") in
            {"REAL", "FAKE"} else None,
        "verdict": _screen_safe(value.get("verdict"))[:60] or None,
        "confidence_percent": pct("confidence_percent"),
        "real_percent": pct("real_percent"),
        "fake_percent": pct("fake_percent"),
        "note": ("Experimental second opinion from text patterns only. "
                 "Not factual proof and not evidence."),
    }



_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def dataset_and_model_record(ml_result: dict,
                             transformer_result: dict | None) -> dict:
    """Real shipped dataset/model record for the Dataset Agent.

    Read from the same metrics files the predictor ships with — the
    agent selects the record for the detected language and reports
    these numbers exactly; it never invents dataset results.  A
    missing/unreadable metrics file is reported honestly as
    unavailable instead of being filled in from memory.
    """
    language = ml_result.get("language") or {}
    code = language.get("code") or "en"
    record = {
        "selected_language": language.get("name") or "English",
        "language_code": code,
        "model": _screen_safe(ml_result.get("model_name")) or
        "Logistic Regression",
        "feature_extraction": "TF-IDF",
        "dataset_name": None,
        "articles_used": None,
        "class_distribution": None,
        "held_out_test_score_percent":
            language.get("model_accuracy_percent"),
        "tfidf_leaning": ml_result.get("leaning"),
        "tfidf_confidence_percent": ml_result.get("confidence_percent"),
        "transformer": _clean_transformer(transformer_result),
        "note": ("Dataset/model scores judge writing patterns only. "
                 "They are not factual proof and cannot change any "
                 "claim status, which rests on retrieved sources."),
    }
    try:
        if code == "en":
            metrics = json.loads(
                (_MODELS_DIR / "metrics.json").read_text("utf-8"))
        else:
            metrics = (json.loads((_MODELS_DIR /
                                   "metrics_multilingual.json")
                                  .read_text("utf-8"))
                       .get("languages") or {}).get(code) or {}
    except (OSError, ValueError):
        metrics = {}
    dataset = metrics.get("dataset") or {}
    if dataset:
        record["dataset_name"] = _screen_safe(
            dataset.get("name"))[:240] or None
        record["articles_used"] = dataset.get("articles_used")             if isinstance(dataset.get("articles_used"), int) else None
        distribution = dataset.get("class_distribution") or {}
        record["class_distribution"] = {
            k: v for k, v in distribution.items()
            if k in {"REAL", "FAKE"} and isinstance(v, int)} or None
        record["model"] = _screen_safe(
            metrics.get("best_model")) or record["model"]
        record["feature_extraction"] = _screen_safe(
            metrics.get("feature_extraction"))[:120] or "TF-IDF"
    else:
        record["dataset_name"] = (
            "Dataset record unavailable on this server; do not "
            "invent dataset details.")
    tfidf_leaning = record["tfidf_leaning"]
    trans_leaning = record["transformer"].get("leaning")
    record["models_disagree"] = bool(
        tfidf_leaning and trans_leaning
        and tfidf_leaning != trans_leaning)
    return record


def build_context(headline: str, text: str, ml_result: dict,
                  evidence: dict | None, source: dict | None = None,
                  claim_verification: dict | None = None,
                  transformer_result: dict | None = None) -> dict:
    headline = _screen_safe(headline)[:500]
    text = _screen_safe(text)[:MAX_INPUT_CHARS]
    evidence = evidence or {}
    # External source collection, before any agent runs: official
    # government/institution websites first, then fact-checkers,
    # then trusted news outlets from different websites.  Only
    # retrieved URLs enter the context; copied/syndicated reports
    # are deduplicated and counted once.
    matches = []
    for key, source_type in (("official_matches", "official"),
                             ("factcheck_matches", "fact-check"),
                             ("trusted_matches", "trusted news")):
        for item in evidence.get(key) or []:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "")
            if not url.startswith(("http://", "https://")):
                continue
            classified = classify_source(
                url, _screen_safe(item.get("publisher")
                                  or item.get("source")))
            matches.append({
                "kind": source_type,
                "source_type": item.get("source_type") or source_type,
                "source": _screen_safe(item.get("publisher")
                                       or item.get("source"))
                or classified["publisher"],
                "publisher": _screen_safe(item.get("publisher")
                                          or item.get("source"))
                or classified["publisher"],
                "domain": _screen_safe(item.get("domain"))
                or classified["domain"],
                "title": _screen_safe(item.get("title")),
                "url": url,
                "published": _screen_safe(item.get("published")),
                "snippet": _screen_safe(item.get("snippet"))[:400],
                "relevance": item.get("relevance"),
                "debunking": bool(item.get("debunking")
                                  or item.get("debunks_claim")),
            })
    # Phase 4: deterministic claims already verified claim-by-claim.
    # Agents may reuse them (and their retrieved URLs) but must not
    # upgrade a claim status without cited retrieved evidence.
    claim_rows = []
    for claim in ((claim_verification or {}).get("claims") or [])[:6]:
        if not isinstance(claim, dict):
            continue
        urls = []
        for key in ("supporting_evidence", "contradicting_evidence",
                    "factcheck_evidence"):
            for item in claim.get(key) or []:
                url = str(item.get("url") or "")
                if url.startswith(("http://", "https://")):
                    urls.append(url)
                    if url not in {m["url"] for m in matches}:
                        classified = classify_source(
                            url, _screen_safe(item.get("publisher")))
                        source_type = (
                            item.get("source_type")
                            or ("fact-check"
                                if key != "supporting_evidence"
                                else classified["source_type"]))
                        matches.append({
                            "kind": source_type,
                            "source_type": source_type,
                            "source": _screen_safe(
                                item.get("publisher"))
                            or classified["publisher"],
                            "publisher": _screen_safe(
                                item.get("publisher"))
                            or classified["publisher"],
                            "domain": _screen_safe(item.get("domain"))
                            or classified["domain"],
                            "title": _screen_safe(item.get("title")),
                            "url": url,
                            "published": _screen_safe(
                                item.get("published_at")),
                            "snippet": _screen_safe(
                                item.get("snippet"))[:400],
                            "relevance": item.get("relevance"),
                            "debunking": key == "contradicting_evidence",
                        })
        claim_rows.append({
            "claim_id": _screen_safe(claim.get("claim_id")),
            "claim": _screen_safe(
                claim.get("claim") or claim.get("text"))[:400],
            "text": _screen_safe(claim.get("text"))[:400],
            "entities_dates_numbers": [
                _screen_safe(x) for x in
                (claim.get("entities_dates_numbers")
                 or entities_dates_numbers(claim.get("entities") or {}))
            ][:12],
            "status": _screen_safe(claim.get("status")),
            "reason": _screen_safe(
                claim.get("reason") or claim.get("explanation"))[:400],
            "explanation": _screen_safe(claim.get("explanation"))[:400],
            "supporting_sources": [
                u for u in (claim.get("supporting_sources") or [])
                if str(u).startswith(("http://", "https://"))][:8],
            "contradicting_sources": [
                u for u in (claim.get("contradicting_sources") or [])
                if str(u).startswith(("http://", "https://"))][:8],
            "single_source": bool(claim.get("single_source")),
            "citations": urls[:8],
        })
    # One entry per real report across all websites, official kept
    # first; at most two reports per publisher so different websites
    # are represented instead of one outlet filling the context.
    matches = dedupe_sources(matches)
    diverse, per_publisher = [], {}
    for match in matches:
        publisher = (match.get("publisher") or match["url"]).lower()
        if per_publisher.get(publisher, 0) >= 2:
            continue
        per_publisher[publisher] = per_publisher.get(publisher, 0) + 1
        diverse.append(match)
    matches = diverse[:16]
    source_collection = {
        "preference_order": ["official government/institution "
                             "websites", "fact-checkers",
                             "trusted news outlets (different "
                             "websites)"],
        "official_count": sum(1 for m in matches
                              if m["source_type"] == "official"),
        "fact_checker_count": sum(1 for m in matches
                                  if m["source_type"] == "fact-check"),
        "trusted_news_count": sum(1 for m in matches
                                  if m["source_type"] == "trusted news"),
        "different_websites": sorted({m["domain"] for m in matches
                                      if m.get("domain")}),
        "independent_reports": len(matches),
        "note": ("Only these retrieved URLs may be cited. Copied or "
                 "syndicated reports were deduplicated and count "
                 "once; official sources are preferred when "
                 "relevant, but one source alone is never final "
                 "proof."),
    }
    language = (ml_result.get("language") or {})
    return {
        "headline": headline,
        "text_excerpt": text,
        "language": language.get("name") or "English",
        "claim_terms": extract_claim(headline, text),
        "ml_writing_style": {
            "verdict": ml_result.get("verdict"),
            "leaning": ml_result.get("leaning"),
            "confidence_percent": ml_result.get("confidence_percent"),
            "note": "Writing-style pattern only. Not factual proof.",
        },
        # Together flow: both model scores travel with the evidence,
        # but neither score is evidence.  Agents judge claims only
        # from retrieved_sources under the strict-editor rules.
        "model_scores": {
            "tfidf_logistic_regression": {
                "verdict": ml_result.get("verdict"),
                "leaning": ml_result.get("leaning"),
                "confidence_percent": ml_result.get("confidence_percent"),
                "role": "primary shipped model; writing style only",
            },
            "transformer_second_opinion": _clean_transformer(
                transformer_result),
            "note": ("Both scores judge text patterns, not facts. "
                     "If they disagree, say the models disagree and "
                     "keep the claim status based only on retrieved "
                     "evidence. Never use either score as evidence."),
        },
        "evidence_state": evidence.get("state"),
        "evidence_headline": _screen_safe(evidence.get("headline")),
        "evidence_summary": _screen_safe(evidence.get("summary")),
        "retrieved_sources": matches,
        "source_collection": source_collection,
        "dataset_and_model": dataset_and_model_record(
            ml_result, transformer_result),
        "agent_jobs": AGENT_ROLES,
        "output_rule": ("Agents work together internally; the user "
                        "sees ONE final answer only, generated once "
                        "by the Final Editor Agent. No per-agent "
                        "answers, no repeated verdict/reason/source "
                        "sections."),
        "claim_verification": {
            "overall_status": _screen_safe(
                (claim_verification or {}).get("overall_status")),
            "claims": claim_rows,
        },
        "source": ({k: _screen_safe(source.get(k))
                    for k in ("type", "title", "author", "note")}
                   | {"url": source.get("url"),
                      "trust": (source.get("trust") or {}).get("label")}
                   ) if source else None,
    }


def _allowed_urls(context: dict) -> set[str]:
    urls = {m["url"] for m in context["retrieved_sources"]}
    if context.get("source") and context["source"].get("url"):
        urls.add(context["source"]["url"])
    return urls


# ----------------------------------------------------------------------
# CrewAI crew.  Imported lazily so the app runs without the package.
def _run_crew(context: dict, api_key: str) -> dict:
    os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
    from crewai import Agent, Crew, LLM, Process, Task

    llm = LLM(model=_model_name(), api_key=api_key, temperature=0.1)
    shared = (
        "You are part of SignalLens Deep Check. " + STRICT_EDITOR_RULES
        + " Use ONLY the JSON context given in your task; the "
        "retrieved_sources in it are the provided search evidence. "
        "Cite only URLs that appear in retrieved_sources. The ML "
        "result judges writing style only and is not factual proof: "
        "calm text can be false and emotional text can be true, so "
        "never use the ML verdict or the tone of the text as evidence "
        "for or against a claim. The context may also carry an "
        "optional local transformer second-opinion score in "
        "model_scores; it is also only a text-pattern opinion, never "
        "evidence, and it cannot upgrade or downgrade any claim "
        "status. If the TF-IDF and transformer leanings disagree, "
        "mention that disagreement as uncertainty. Source preference "
        "is official government/institution websites first, then "
        "fact-checkers, then trusted news outlets from different "
        "websites; copied/syndicated reports count once (see "
        "source_collection). The dataset_and_model record is the "
        "only dataset/model information you may state: report its "
        "numbers exactly, never invent dataset results, and treat "
        "every model score as a writing-pattern opinion, not proof. "
        "You are one of nine specialist agents working together; "
        "your output is internal working notes for the next agent, "
        "not an answer for the user. Only the Final Editor Agent "
        "writes the single final answer. Never claim 100% "
        "certainty; missing evidence is UNVERIFIED. "
        "Write in simple, clear English."
    )
    specs = [
        ("News Extraction Agent",
         "Confirm what was extracted: headline, language, source "
         "type, publisher/date if given, and any extraction limits. "
         "Internal notes only.",
         "Short extraction notes with limits."),
        ("Dataset and Model Agent",
         "Use dataset_and_model and model_scores in the context. "
         "State which language dataset/model record was selected, "
         "the TF-IDF leaning/confidence and the transformer "
         "second opinion exactly as given (or unavailable), and "
         "whether the models disagree. Never invent dataset "
         "results. These scores judge writing patterns only and "
         "cannot decide any claim. Internal notes only.",
         "Dataset/model selection notes with exact given scores."),
        ("Claim Extraction Agent",
         "List the individual factual claims in the text, separating "
         "facts from opinion. Keep each claim faithful to the text. "
         "Internal notes only.",
         "Numbered list of at most 6 factual claims."),
        ("Official Source Agent",
         "Review only retrieved_sources with source_type official. "
         "Say which claims they support or contradict, with exact "
         "URLs, publisher and date. If there are no official "
         "sources, say so plainly. Internal notes only.",
         "Official-source findings with exact URLs, or 'none'."),
        ("External Website Research Agent",
         "Review retrieved trusted-news reports from different "
         "websites. Say which claims they support, with exact URLs; "
         "copied/syndicated reports count once and one website "
         "alone is not final proof. Internal notes only.",
         "Trusted-website findings with exact URLs, or 'none'."),
        ("Fact-Checking Agent",
         "Review retrieved fact-checks by their own verdict wording. "
         "Say whether any debunk, qualify or support the claims, "
         "with exact URLs. Internal notes only.",
         "Fact-check findings with exact URLs, or 'none'."),
        ("Date and Old News Agent",
         "Check every retrieved source date and the submitted "
         "source date. Flag old events presented as new "
         "(OUT OF CONTEXT), undated material, and date conflicts. "
         "Internal notes only.",
         "Date findings per claim, or 'no date problem found'."),
        ("Contradiction and Mixed Evidence Agent",
         "Compare supporting vs contradicting evidence claim by "
         "claim across official, fact-check and trusted sources. "
         "Name real contradictions, single-source claims and "
         "claims with no evidence (UNVERIFIED). Internal notes "
         "only.",
         "Claim-by-claim contradiction comparison."),
        ("Final Editor Agent",
         "Write the ONE final answer from all previous agent work. "
         "Choose UNVERIFIED when evidence is insufficient. Do not "
         "repeat per-agent answers.",
         "One JSON object only, matching the schema in the task."),
    ]
    agents, tasks = [], []
    context_json = json.dumps(context, ensure_ascii=False)[:24_000]
    for index, (role, goal, expected) in enumerate(specs):
        agent = Agent(role=role, goal=goal, backstory=shared, llm=llm,
                      allow_delegation=False, verbose=False, max_iter=2)
        description = goal
        if index == 0:
            description += f"\n\nCONTEXT JSON:\n{context_json}"
        if index == len(specs) - 1:
            description += (
                "\n\nReturn ONLY one JSON object with keys: "
                '"status" (one of SUPPORTED, CONTRADICTED, '
                "PARTLY SUPPORTED, MISLEADING, OUT OF CONTEXT, "
                'MIXED EVIDENCE, UNVERIFIED), "explanation" (1-2 plain '
                'sentences), "claims" (list of objects, one per claim, '
                'each with "claim" exact claim text, '
                '"entities_dates_numbers" list of key names, places, '
                'dates and numbers checked, "status" from the same '
                'list, "reason" 1-2 plain sentences on what the '
                'evidence says, "supporting_sources" list of matching '
                'URLs from the provided evidence only, '
                '"contradicting_sources" list of disproving URLs from '
                'the provided evidence only), "citations" (list of '
                'exact retrieved URLs), "limitations" (list of short '
                'strings). Missing evidence is UNVERIFIED, one source '
                'alone is at most PARTLY SUPPORTED, and an old event '
                'presented as new is OUT OF CONTEXT.')
        task = Task(description=description, expected_output=expected,
                    agent=agent,
                    context=tasks[-1:] if tasks else None)
        agents.append(agent)
        tasks.append(task)

    crew = Crew(agents=agents, tasks=tasks,
                process=Process.sequential, verbose=False)
    result = crew.kickoff()
    # Agent working notes stay internal: only names/jobs are kept,
    # so no separate per-agent answer can reach the user or storage.
    steps = [{"agent": role["name"], "job": role["job"],
              "summary": "Completed: " + role["job"]}
             for role in AGENT_ROLES]
    return {"raw": str(getattr(result, "raw", result)), "agent_steps": steps}


# ----------------------------------------------------------------------
# Parsing + honesty guards.  LLM output is never trusted blindly.
def _parse_report(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    text = str(raw or "")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object")
    return json.loads(text[start:end + 1])


def _clean_citations(values, allowed: set[str]) -> list[str]:
    cleaned = []
    for value in values or []:
        url = str(value).strip().rstrip(".,)")
        if url in allowed and url not in cleaned:
            cleaned.append(url)
    return cleaned[:MAX_CITATIONS]


def _scrub_certainty(text: str) -> str:
    return re.sub(r"\b100\s*%\s*(certain|correct|true|accurate|sure)?",
                  "[certainty claim removed]", text, flags=re.I)


def _with_single_source_note(text: str) -> str:
    """Append the one-source note inside the two-sentence limit."""
    if "only one source" in text.lower():
        return two_sentences(text)
    first = re.split(r"(?<=[.!?])\s+", text.strip())[0] if text.strip() else ""
    note = "Only one source supports this claim, so it is not final proof."
    return f"{first} {note}".strip() if first else note


def _strip_unknown_urls(text: str, allowed: set[str]) -> str:
    def replace(match):
        url = match.group(0).rstrip(".,)")
        return match.group(0) if url in allowed else "[source link removed]"
    return _URL_RE.sub(replace, text)


def _fallback_status(context: dict) -> str:
    return {
        "supported": "SUPPORTED",
        "one_trusted": "PARTLY SUPPORTED",
        "fact_check_found": "CONTRADICTED",
        "mixed": "MIXED EVIDENCE",
    }.get(context.get("evidence_state") or "", "UNVERIFIED")



def _independent_count(urls, context: dict) -> int:
    """Independent reports behind cited URLs.

    Same publisher, or near-identical headlines (copied/syndicated
    wire copy on different websites), count as one report.
    """
    by_url = {m["url"]: m for m in context["retrieved_sources"]}
    groups: list[dict] = []
    for url in dict.fromkeys(urls or []):
        match = by_url.get(url) or {"publisher": url, "title": ""}
        publisher = (match.get("publisher") or match.get("source")
                     or url).lower()
        words = {w for w in re.findall(
            r"[a-z0-9]+", (match.get("title") or "").lower())
            if len(w) > 2}
        for group in groups:
            overlap = (len(words & group["words"])
                       / max(len(words | group["words"]), 1))
            if publisher == group["publisher"] or (
                    words and overlap >= 0.7):
                group["words"] |= words
                break
        else:
            groups.append({"publisher": publisher, "words": words})
    return len(groups)


def validate_report(report: dict, context: dict) -> dict:
    """Enforce the strict-editor rules on agent output, server-side.

    Only retrieved URLs survive; missing evidence is UNVERIFIED;
    one source alone is at most PARTLY SUPPORTED; CONTRADICTED
    needs a retrieved fact-check; a deterministic OUT OF CONTEXT
    claim cannot be upgraded by the agents.
    """
    allowed = _allowed_urls(context)
    status = str(report.get("status") or "").strip().upper()
    if status not in STATUSES:
        status = _fallback_status(context)
    citations = _clean_citations(report.get("citations"), allowed)
    factcheck_urls = {m["url"] for m in context["retrieved_sources"]
                      if m["kind"] == "fact-check"}
    debunk_urls = {m["url"] for m in context["retrieved_sources"]
                   if m["kind"] == "fact-check" and m.get("debunking")}
    publisher_by_url = {m["url"]: (m.get("publisher")
                                   or m.get("source")
                                   or m["url"]).lower()
                        for m in context["retrieved_sources"]}

    claims = []
    for item in (report.get("claims") or [])[:MAX_CLAIMS]:
        if not isinstance(item, dict):
            continue
        supporting = _clean_citations(
            item.get("supporting_sources"), allowed)
        contradicting = _clean_citations(
            item.get("contradicting_sources"), allowed)
        # Backward compatible: old "citations" count as supporting
        # only when the new fields are absent.
        legacy = _clean_citations(item.get("citations"), allowed)
        if not supporting and not contradicting:
            supporting = [u for u in legacy if u not in debunk_urls]
            contradicting = [u for u in legacy if u in debunk_urls]
        claim_citations = list(dict.fromkeys(supporting + contradicting))
        claim_status = str(item.get("status") or "").strip().upper()
        if claim_status not in STATUSES:
            claim_status = "UNVERIFIED"
        # Per-claim honesty guards (strict-editor rules 3 and 4).
        if not claim_citations:
            if claim_status != "VERIFICATION UNAVAILABLE":
                claim_status = "UNVERIFIED"
        elif claim_status == "CONTRADICTED" and not (
                set(contradicting) & factcheck_urls):
            claim_status = ("MIXED EVIDENCE" if supporting
                            else "UNVERIFIED")
        elif claim_status in {"SUPPORTED", "PARTLY SUPPORTED"} \
                and set(contradicting) & debunk_urls:
            claim_status = "MIXED EVIDENCE"
        elif claim_status == "SUPPORTED":
            if _independent_count(supporting, context) < 2:
                claim_status = "PARTLY SUPPORTED"
        reason = two_sentences(_scrub_certainty(_strip_unknown_urls(
            _screen_safe(item.get("reason") or item.get("finding"))[:400],
            allowed)))
        if claim_status == "UNVERIFIED" and not claim_citations:
            reason = ("No matching source was found in the retrieved "
                      "evidence for this claim. Missing evidence is "
                      "UNVERIFIED, never fake.")
        elif claim_status == "PARTLY SUPPORTED" and \
                _independent_count(supporting, context) == 1 \
                and "only one source" not in reason.lower():
            reason = _with_single_source_note(reason)
        entities = item.get("entities_dates_numbers")
        if not isinstance(entities, list):
            entities = []
        claims.append({
            "claim": _strip_unknown_urls(
                _screen_safe(item.get("claim"))[:300], allowed),
            "entities_dates_numbers": [
                _screen_safe(x)[:80] for x in entities[:12] if x],
            "status": claim_status,
            "reason": reason,
            "supporting_sources": supporting,
            "contradicting_sources": contradicting,
            "single_source": _independent_count(
                supporting + contradicting, context) == 1,
            # Backward-compatible aliases for the existing UI.
            "finding": reason,
            "citations": claim_citations,
        })
        for url in claim_citations:
            if url not in citations:
                citations.append(url)
    citations = citations[:MAX_CITATIONS]

    # Overall honesty guards: every verdict except UNVERIFIED needs
    # retrieved evidence behind it; agents cannot assert from memory.
    if status != "UNVERIFIED" and not citations:
        status = "UNVERIFIED"
    deterministic = (context.get("claim_verification") or {}).get(
        "claims") or []
    if status in {"SUPPORTED", "PARTLY SUPPORTED", "MIXED EVIDENCE"} \
            and any(c.get("status") == "OUT OF CONTEXT"
                    for c in deterministic if isinstance(c, dict)):
        # Rule 5: agents cannot upgrade old-as-new material.
        status = "OUT OF CONTEXT"
    if status == "CONTRADICTED" and not (set(citations) & factcheck_urls):
        status = "MIXED EVIDENCE" if citations else "UNVERIFIED"
    if status in {"SUPPORTED", "PARTLY SUPPORTED"} \
            and set(citations) & debunk_urls:
        # Cited evidence includes a debunk: cannot call it supported.
        status = "MIXED EVIDENCE"
    if status == "SUPPORTED":
        # Rule 4: one independent report alone is not final proof,
        # however many websites copied it.
        if _independent_count(
                [u for u in citations if u not in debunk_urls],
                context) < 2:
            status = "PARTLY SUPPORTED"
    if not context["retrieved_sources"]:
        status = "UNVERIFIED"

    explanation = two_sentences(_scrub_certainty(_strip_unknown_urls(
        _screen_safe(report.get("explanation"))[:900], allowed)))
    if status == "PARTLY SUPPORTED" and "only one source" not in \
            explanation.lower() and \
            _independent_count(citations, context) == 1:
        explanation = _with_single_source_note(explanation)
    if not explanation:
        explanation = (
            "Deep Check could not produce a clear explanation from the "
            "retrieved evidence, so this stays unverified. Open the "
            "source links and judge the claim yourself.")
    limitations = [_screen_safe(x)[:200]
                   for x in (report.get("limitations") or [])[:4] if x]
    limitations.append(
        "Agents reviewed only the sources SignalLens retrieved. "
        "Writing style is separate from factual truth: calm text "
        "can be false and emotional text can be true. This is "
        "verification support, not proof, and never 100%.")
    return {
        "status": status,
        "explanation": explanation,
        "reason": explanation,
        "claims": claims,
        "citations": citations,
        "limitations": limitations,
    }



def build_final_answer(report: dict, context: dict) -> dict:
    """The single answer the user sees, assembled once.

    Verdict and reason appear exactly once; claims form one short
    table; sources used are grouped official / fact-checker /
    trusted news with publisher, type, date and link; model scores
    sit in one clearly-labelled pattern-score line with any
    disagreement stated.  Nothing is repeated elsewhere.
    """
    cited = set(report["citations"])
    groups = {"official": [], "fact_checkers": [], "trusted_news": []}
    for match in context["retrieved_sources"]:
        if match["url"] not in cited:
            continue
        entry = {
            "publisher": match.get("publisher") or match.get("source"),
            "source_type": match["source_type"],
            "domain": match.get("domain"),
            "title": match.get("title"),
            "url": match["url"],
            "published": match.get("published") or None,
            "syndicated_copies": match.get("syndicated_copies", 0),
        }
        key = {"official": "official", "fact-check": "fact_checkers",
               "trusted news": "trusted_news"}.get(
                   match["source_type"], "trusted_news")
        groups[key].append(entry)
    scores = context["model_scores"]
    tfidf = scores["tfidf_logistic_regression"]
    transformer = scores["transformer_second_opinion"]
    disagree = bool(tfidf.get("leaning") and transformer.get("leaning")
                    and tfidf["leaning"] != transformer["leaning"])
    return {
        "generated_once": True,
        "verdict": report["status"],
        "status": report["status"],
        "reason": report["reason"],
        "claims_table": [{
            "claim": claim["claim"],
            "status": claim["status"],
            "reason": claim["reason"],
            "entities_dates_numbers":
                claim["entities_dates_numbers"],
            "single_source": claim["single_source"],
        } for claim in report["claims"]],
        "sources_used": groups,
        "source_collection": context.get("source_collection"),
        "model_scores": {
            "tfidf": tfidf,
            "transformer": transformer,
            "models_disagree": disagree,
            "note": ("Pattern scores only — not proof. "
                     + ("The two models disagree, so treat the "
                        "pattern score as uncertain; the verdict "
                        "above rests on retrieved sources. "
                        if disagree else "")
                     + "Claim statuses rest on retrieved sources."),
        },
        "dataset_and_model": context.get("dataset_and_model"),
        "agents_worked_together": AGENT_ROLES,
        "limitations": report["limitations"],
    }


def run_deep_check(headline: str, text: str, ml_result: dict,
                   evidence: dict | None, source: dict | None = None,
                   runner=None, claim_verification: dict | None = None,
                   transformer_result: dict | None = None,
                   transformer_scorer=None) -> dict:
    """Run Deep Check or raise DeepCheckUnavailable with a setup message.

    ``runner`` is injectable for tests: runner(context, api_key) ->
    {"raw": ...}.  Agent working notes are internal and are never
    returned for display; the result carries one ``final_answer``.
    """
    language_code = (ml_result.get("language") or {}).get("code")
    if language_code == "pa":
        raise DeepCheckUnavailable(
            "language_not_searched",
            "Deep Check is not available for Punjabi yet, because "
            "SignalLens does not send Punjabi script text to outside "
            "services. The normal Punjabi check above still works.")
    api_key = _require_setup() if runner is None else "test-key"
    if transformer_result is None:
        # Optional and graceful: unavailable transformer never blocks
        # Deep Check; TF-IDF + evidence + claims still go to CrewAI.
        transformer_result = predict_transformer(
            headline, text, language_code=language_code,
            scorer=transformer_scorer)
    context = build_context(headline, text, ml_result, evidence, source,
                            claim_verification=claim_verification,
                            transformer_result=transformer_result)

    if not _run_lock.acquire(blocking=False):
        raise DeepCheckUnavailable(
            "busy",
            "Another Deep Check is already running. Wait for it to "
            "finish, then try again.")
    started = time.perf_counter()
    timeout = float(os.environ.get("SIGNALLENS_DEEP_TIMEOUT", "90"))
    timeout = min(max(timeout, 0.2), 180.0)
    run = runner or _run_crew
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(run, context, api_key)
    try:
        outcome = future.result(timeout=timeout)
    except FutureTimeout:
        # The crew thread cannot be killed safely; let it finish in
        # the background but keep the one-at-a-time lock until it
        # really ends, so quota is never spent by two crews at once.
        pool.shutdown(wait=False, cancel_futures=True)
        future.add_done_callback(lambda _f: _run_lock.release())
        raise DeepCheckUnavailable(
            "timeout",
            "Deep Check took too long. It may still be finishing in "
            "the background, so wait a minute before trying again. "
            "The normal result above still stands.")
    except DeepCheckUnavailable:
        pool.shutdown(wait=False)
        _run_lock.release()
        raise
    except Exception as exc:
        pool.shutdown(wait=False)
        _run_lock.release()
        raise _classify_crew_error(exc) from None
    pool.shutdown(wait=False)
    _run_lock.release()

    try:
        report = validate_report(_parse_report(outcome.get("raw")), context)
    except Exception:
        report = validate_report({}, context)
    # One final answer only: per-agent working notes are never
    # returned for display, whatever the runner produced.
    steps = [{"agent": role["name"], "job": role["job"],
              "summary": "Completed: " + role["job"]}
             for role in AGENT_ROLES]
    sources = [{k: m.get(k) for k in (
                    "kind", "source_type", "source", "publisher",
                    "domain", "title", "url", "published", "debunking",
                    "syndicated_copies")}
               for m in context["retrieved_sources"]
               if m["url"] in report["citations"]]
    final_answer = build_final_answer(report, context)
    return {
        "deep_check": True,
        "status": report["status"],
        "explanation": report["explanation"],
        "reason": report["reason"],
        "claims": report["claims"],
        "citations": report["citations"],
        "sources": sources,
        "agent_steps": steps,
        "limitations": report["limitations"],
        "model": _model_name(),
        "processing_time_ms": round((time.perf_counter() - started) * 1000),
        "ml_verdict_separate": True,
        "model_scores": context["model_scores"],
        "transformer": context["model_scores"][
            "transformer_second_opinion"],
        "final_answer": final_answer,
        "one_final_answer": True,
        "agents": AGENT_ROLES,
        "source_collection": context.get("source_collection"),
        "dataset_and_model": context.get("dataset_and_model"),
        "together_flow": ("Official sources + trusted websites + "
                          "fact-checkers + TF-IDF/transformer pattern "
                          "scores + claims -> nine specialist CrewAI "
                          "agents -> one final answer"),
    }
