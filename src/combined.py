"""One visible ML + evidence + CrewAI flow for SignalLens.

The combined panel is deliberately stable for success and failure:
TF-IDF, transformer status, evidence/claims, CrewAI/provider status,
and exactly one final answer are always present.  Model scores are
pattern opinions, never evidence.  When CrewAI cannot run, the final
answer is the deterministic evidence-first assessment and the exact
CrewAI blocker is shown instead of hiding the ML result.
"""

from __future__ import annotations

import re

from src.collection_log import build_collection_log
from src.overall import display_verdict_for

_REMOVED_SCRIPT_RE = re.compile("[\u0900-\u097f\ua8e0-\ua8ff\u0a00-\u0a7f]+")


def _safe(value, limit=600):
    return " ".join(_REMOVED_SCRIPT_RE.sub(
        " ", str(value or "")).split())[:limit]


def _ml_summary(result: dict) -> dict:
    language = result.get("language") or {}
    probabilities = result.get("probabilities") or {}
    return {
        "status": "completed",
        "model": _safe(result.get("model_name") or
                       "TF-IDF + Logistic Regression", 120),
        "feature_extraction": "TF-IDF",
        "verdict": _safe(result.get("verdict"), 80),
        "verdict_status": _safe(result.get("verdict_status"), 40),
        "leaning": result.get("leaning") if result.get("leaning")
        in {"REAL", "FAKE"} else None,
        "confidence_percent": result.get("confidence_percent"),
        "real_percent": round(float(probabilities.get("real", 0)) * 100, 1)
        if isinstance(probabilities.get("real"), (int, float)) else None,
        "fake_percent": round(float(probabilities.get("fake", 0)) * 100, 1)
        if isinstance(probabilities.get("fake"), (int, float)) else None,
        "language": _safe(language.get("name") or "English", 40),
        "language_code": _safe(language.get("code"), 10),
        "held_out_test_score_percent":
            language.get("model_accuracy_percent"),
        "reliability": _safe(result.get("reliability"), 40),
        "note": ("Writing-pattern opinion only — not factual proof "
                 "and not evidence."),
    }


def _transformer_summary(value: dict | None) -> dict:
    value = value if isinstance(value, dict) else {}
    available = bool(value.get("available"))
    return {
        "status": "completed" if available else "unavailable",
        "available": available,
        "state": _safe(value.get("state") or "unavailable", 60),
        "message": _safe(value.get("message") or value.get("reason"), 300),
        "model": _safe(value.get("model"), 120) or None,
        "leaning": value.get("leaning") if value.get("leaning")
        in {"REAL", "FAKE"} else None,
        "verdict": _safe(value.get("verdict"), 80) or None,
        "confidence_percent": value.get("confidence_percent"),
        "real_percent": value.get("real_percent"),
        "fake_percent": value.get("fake_percent"),
        "note": ("Second writing-pattern opinion only — not factual "
                 "proof and not evidence."),
    }


def _evidence_summary(evidence: dict | None,
                      claims: dict | None) -> dict:
    evidence = evidence if isinstance(evidence, dict) else {}
    claims = claims if isinstance(claims, dict) else {}
    claim_items = claims.get("claims") or []
    statuses = {}
    for claim in claim_items:
        if isinstance(claim, dict):
            status = _safe(claim.get("status") or "UNVERIFIED", 60)
            statuses[status] = statuses.get(status, 0) + 1
    state = _safe(evidence.get("state") or "unavailable", 60)
    return {
        "status": "completed" if evidence else "unavailable",
        "state": state,
        "headline": _safe(evidence.get("headline") or
                          "Evidence check unavailable", 160),
        "summary": _safe(evidence.get("summary"), 600),
        "independent_source_count":
            evidence.get("independent_source_count"),
        "official_count": len(evidence.get("official_matches") or []),
        "fact_check_count": len(evidence.get("factcheck_matches") or []),
        "trusted_news_count": len(evidence.get("trusted_matches") or []),
        "claims": {
            "status": _safe(claims.get("overall_status") or
                            "UNVERIFIED", 60),
            "summary": _safe(claims.get("summary"), 600),
            "checked_count": len(claim_items),
            "status_counts": statuses,
        },
        "note": ("Missing evidence stays UNVERIFIED; it is never "
                 "treated as fake."),
    }


def _background(knowledge: dict | None) -> dict:
    knowledge = knowledge if isinstance(knowledge, dict) else {}
    items = []
    for item in (knowledge.get("items") or [])[:10]:
        if not isinstance(item, dict) or not str(
                item.get("url") or "").startswith(("http://", "https://")):
            continue
        items.append({
            "source": _safe(item.get("source")
                            or item.get("publisher"), 80),
            "publisher": _safe(item.get("publisher")
                               or item.get("source"), 80),
            "domain": _safe(item.get("domain"), 80),
            "title": _safe(item.get("title"), 220),
            "url": item["url"],
            "published": _safe(item.get("published"), 40) or None,
            "extract": _safe(item.get("extract")
                             or item.get("snippet"), 500),
            "source_type": _safe(item.get("source_type"), 40),
            "classification_note": _safe(
                item.get("classification_note"), 240),
            "background_only": bool(item.get("background_only")),
            "syndicated_copies": item.get("syndicated_copies", 0),
        })
    return {
        "status": _safe(knowledge.get("status") or "unavailable", 40),
        "message": _safe(knowledge.get("message"), 400),
        "sources_checked": [_safe(x, 80) for x in
                            (knowledge.get("sources_checked") or [])][:7],
        "sources_with_results": [_safe(x, 80) for x in
                                 (knowledge.get(
                                     "sources_with_results") or [])][:7],
        "source_statuses": [{
            "source": _safe(entry.get("source"), 80),
            "domains": [_safe(d, 80) for d in
                        entry.get("domains") or []],
            "status": _safe(entry.get("status"), 40),
            "reason": _safe(entry.get("reason"), 300),
            "items_found": entry.get("items_found", 0),
            "source_type": _safe(entry.get("source_type"), 40),
        } for entry in (knowledge.get("source_statuses") or [])[:7]
            if isinstance(entry, dict)],
        "items": items,
        "note": _safe(knowledge.get("note"), 600),
    }


def fallback_final_answer(overall: dict, evidence: dict | None,
                          claims: dict | None,
                          crewai: dict,
                          knowledge: dict | None = None,
                          collection_log: dict | None = None) -> dict:
    """Deterministic one-answer fallback when CrewAI cannot finish."""
    overall = overall if isinstance(overall, dict) else {}
    status_map = {
        "supported": "SUPPORTED",
        "partly_supported": "PARTLY SUPPORTED",
        "contradicted": "CONTRADICTED",
        "mixed": "MIXED EVIDENCE",
    }
    verdict = status_map.get(overall.get("status"), "UNVERIFIED")
    claim_items = (claims or {}).get("claims") or []
    return {
        "generated_once": True,
        "source": "ml_evidence_fallback",
        "verdict": verdict,
        "status": verdict,
        "headline": _safe(overall.get("headline") or
                          "Unverified — evidence check unavailable", 160),
        "reason": _safe(overall.get("detail") or
                        "No matching evidence was retrieved, so this "
                        "claim stays UNVERIFIED.", 900),
        "claims_table": [{
            "claim": _safe(claim.get("claim") or claim.get("text"), 500),
            "status": _safe(claim.get("status") or "UNVERIFIED", 60),
            "reason": _safe(claim.get("reason") or
                            claim.get("explanation"), 600),
            "entities_dates_numbers":
                claim.get("entities_dates_numbers") or [],
            "single_source": bool(claim.get("single_source_note")),
            "supporting_sources": [],
            "contradicting_sources": [],
        } for claim in claim_items if isinstance(claim, dict)],
        "sources_used": {"official": [], "fact_checkers": [],
                         "trusted_news": []},
        "background_information": _background(knowledge),
        "collection_log": collection_log or {},
        "what_is_still_unknown": [
            "CrewAI did not complete, so this answer rests on the "
            "ML result and retrieved evidence only.",
            "This is verification support, not proof, and never 100%.",
        ],
        "structure": ["Verdict", "Why", "Claim check", "Sources",
                      "Background information",
                      "Where data was collected", "Model scores",
                      "What is still unknown"],
        "limitations": [
            _safe(crewai.get("message"), 500),
            "ML and transformer scores are writing-pattern opinions, "
            "not evidence. Missing evidence is UNVERIFIED, never fake.",
        ],
    }


def build_combined(*, ml_result: dict, evidence: dict | None,
                   claims: dict | None, transformer: dict | None,
                   crewai: dict, final_answer: dict,
                   overall: dict | None = None,
                   knowledge: dict | None = None,
                   dataset_record: dict | None = None) -> dict:
    """Build the stable combined/together response section."""
    ml = _ml_summary(ml_result)
    trans = _transformer_summary(transformer)
    evidence_part = _evidence_summary(evidence, claims)
    crewai_part = {
        "status": _safe(crewai.get("status") or "failed", 40),
        "agents": crewai.get("agents") or [],
        "agent_count": len(crewai.get("agents") or []),
        "provider": crewai.get("provider"),
        "provider_label": crewai.get("provider_label"),
        "provider_model": crewai.get("provider_model"),
        "provider_attempts": crewai.get("provider_attempts") or [],
        "fallback_used": bool(crewai.get("fallback_used")),
        "code": crewai.get("code"),
        "message": _safe(crewai.get("message"), 700),
        "setup": [_safe(step, 500) for step in
                  (crewai.get("setup") or [])],
        "provider_order": ["gemini", "groq"],
        "note": ("Twelve CrewAI agents receive the ML scores, "
                 "transformer status, retrieved evidence and claims "
                 "together. Gemini runs first; Groq is fallback."),
    }
    collection_log = build_collection_log(
        ml_result=ml_result, transformer=transformer,
        evidence=evidence, knowledge=knowledge,
        dataset_record=dataset_record)
    final_answer = dict(final_answer or {})
    final_answer["collection_log"] = collection_log
    structure = list(final_answer.get("structure") or [])
    if structure and "Where data was collected" not in structure:
        index = (structure.index("Background information") + 1
                 if "Background information" in structure
                 else len(structure))
        structure.insert(index, "Where data was collected")
        final_answer["structure"] = structure
    display = display_verdict_for(
        overall, {**ml_result, "real_percent": ml["real_percent"],
                  "fake_percent": ml["fake_percent"]},
        final_answer=final_answer)
    steps = [
        {"id": "ml_tfidf", "label": "1. TF-IDF ML model",
         "status": ml["status"],
         "detail": f"{ml['verdict']} · {ml['confidence_percent']}% "
                   "pattern score"},
        {"id": "transformer", "label": "2. Transformer second opinion",
         "status": trans["status"],
         "detail": (f"{trans['leaning']} · "
                    f"{trans['confidence_percent']}% pattern score"
                    if trans["available"] else
                    trans["message"] or trans["state"])},
        {"id": "evidence_claims",
         "label": "3. Live evidence + claims",
         "status": evidence_part["status"],
         "detail": evidence_part["headline"]},
        {"id": "crewai", "label": "4. CrewAI 12 agents",
         "status": crewai_part["status"],
         "detail": crewai_part["message"] or
         (f"Completed by {crewai_part['provider_label']}"
          if crewai_part["provider_label"] else "CrewAI status shown")},
        {"id": "final_answer", "label": "5. One final answer",
         "status": "completed",
         "detail": display["word"]},
    ]
    return {
        "mode": "ml_crewai_together",
        "one_click": True,
        "title": "ML + CrewAI together",
        "steps": steps,
        "ml": ml,
        "transformer": trans,
        "evidence": evidence_part,
        "knowledge_sources": _background(
            knowledge or final_answer.get("background_information")),
        "collection_log": collection_log,
        "crewai": crewai_part,
        "overall": overall or {},
        "display_verdict": display,
        "final_answer": final_answer,
        "one_final_answer": True,
        "note": ("One flow: TF-IDF ML + transformer status + live "
                 "evidence/claims are given to CrewAI together; "
                 "you see one final answer."),
    }
