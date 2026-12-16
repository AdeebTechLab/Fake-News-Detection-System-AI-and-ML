"""Strict neutral fact-checking editor rules (Muhammad Akhtar's spec).

1. Only provided/retrieved evidence; never invent facts/dates/links.
2. Writing style is separate from factual truth.
3. Missing evidence is UNVERIFIED, never CONTRADICTED/FAKE.
4. One source alone is not final proof (note + at most PARTLY).
5. Old event presented as new is OUT OF CONTEXT.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.claims import (STATUSES, STRICT_EDITOR_RULES,  # noqa: E402
                        STYLE_VS_TRUTH_NOTE, verify_claims)
from src.deep_check import build_context, validate_report  # noqa: E402
from tests.test_phase4_claims import BODY, HEADLINE, match, \
    search_returning  # noqa: E402


def _sentences(text):
    return [p for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]


def test_claim_json_schema_exact_fields_and_retrieved_urls_only():
    trusted = [
        match("Dawn", "Finance minister announces budget in Islamabad",
              "https://www.dawn.com/news/1"),
        match("Geo News", "Budget announced, inflation falls in Pakistan",
              "https://www.geo.tv/latest/2"),
    ]
    report = verify_claims(HEADLINE, BODY,
                           search_fn=search_returning(trusted, []))
    claim = report["claims"][0]
    for field in ("claim", "entities_dates_numbers", "status",
                  "reason", "supporting_sources",
                  "contradicting_sources"):
        assert field in claim
    assert claim["claim"] == claim["text"]
    assert "Islamabad" in claim["entities_dates_numbers"]
    assert "500" in claim["entities_dates_numbers"]
    assert claim["status"] in STATUSES
    assert 1 <= len(_sentences(claim["reason"])) <= 2
    assert set(claim["supporting_sources"]) <= {
        "https://www.dawn.com/news/1", "https://www.geo.tv/latest/2"}
    assert claim["contradicting_sources"] == []
    # Phase 4 compatibility fields still present.
    assert claim["supporting_evidence"][0]["publisher"] == "Dawn"


def test_one_source_partly_with_explicit_note():
    report = verify_claims(HEADLINE, BODY, search_fn=search_returning(
        [match("Dawn", "Budget announced in Islamabad",
               "https://www.dawn.com/news/1")], []))
    claim = report["claims"][0]
    assert claim["status"] == "PARTLY SUPPORTED"
    assert claim["single_source"] is True
    assert "only one source" in claim["reason"].lower()
    assert "not final proof" in claim["single_source_note"]


def test_single_supporting_factcheck_is_partly_not_supported():
    factcheck = match("Soch Fact Check",
                      "Fact check: budget claim is true",
                      "https://www.sochfactcheck.com/budget-true")
    factcheck["kind"] = "factcheck"
    report = verify_claims(HEADLINE, BODY, search_fn=search_returning(
        [], [factcheck], state="fact_check_found"))
    claim = report["claims"][0]
    assert claim["status"] == "PARTLY SUPPORTED"
    assert claim["single_source"] is True
    assert "only one source" in claim["reason"].lower()


def test_missing_evidence_unverified_never_contradicted_or_fake():
    report = verify_claims(HEADLINE, BODY, search_fn=search_returning(
        [], [], state="not_found"))
    for claim in report["claims"]:
        assert claim["status"] == "UNVERIFIED"
        assert claim["supporting_sources"] == []
        assert claim["contradicting_sources"] == []
        assert "never fake" in claim["reason"]
    assert report["overall_status"] == "UNVERIFIED"


def test_old_event_presented_as_new_out_of_context_even_if_reported():
    trusted = [
        match("Dawn", "Finance minister announces budget in Islamabad",
              "https://www.dawn.com/news/1"),
        match("Geo News", "Budget announced, inflation falls",
              "https://www.geo.tv/latest/2"),
    ]
    report = verify_claims(
        "Breaking news: budget announced in Islamabad today", BODY,
        source={"publisher": "Example", "published_at": "2020-01-01"},
        search_fn=search_returning(trusted, []))
    claim = report["claims"][0]
    assert claim["status"] == "OUT OF CONTEXT"
    assert "2020-01-01" in claim["reason"]
    assert report["overall_status"] == "OUT OF CONTEXT"


def test_style_vs_truth_wording_in_rules_and_report_note():
    assert "calm text can be false" in STRICT_EDITOR_RULES
    assert "emotional text can be true" in STRICT_EDITOR_RULES
    assert "UNVERIFIED, never" in STRICT_EDITOR_RULES
    assert "calm text can" in STYLE_VS_TRUTH_NOTE
    report = verify_claims(HEADLINE, BODY, search_fn=search_returning(
        [], [], state="not_found"))
    assert "calm text can" in report["note"]
    assert "emotional text can" in report["note"]


ML = {"verdict": "Real News", "leaning": "REAL",
      "confidence_percent": 88.0,
      "language": {"code": "en", "name": "English"}}
EVIDENCE = {
    "state": "supported",
    "trusted_matches": [
        {"source": "Dawn", "title": "Budget announced",
         "url": "https://www.dawn.com/news/1", "published": "today",
         "snippet": "Budget announced in Islamabad."}],
    "factcheck_matches": [
        {"source": "Soch Fact Check", "title": "Budget claim is false",
         "url": "https://www.sochfactcheck.com/budget",
         "published": "today", "snippet": "Claim is false.",
         "debunking": True}],
}


def test_deep_check_invented_urls_stripped_from_both_source_lists():
    context = build_context(HEADLINE, BODY, ML, EVIDENCE)
    report = validate_report({
        "status": "SUPPORTED",
        "explanation": "See https://invented.example.com/x for proof. "
                       "It is certainly true. Third sentence here.",
        "claims": [{
            "claim": HEADLINE,
            "entities_dates_numbers": ["Islamabad", "500"],
            "status": "SUPPORTED",
            "reason": "Dawn reports it. See "
                      "https://invented.example.com/y too.",
            "supporting_sources": ["https://www.dawn.com/news/1",
                                   "https://invented.example.com/y"],
            "contradicting_sources": ["https://invented.example.com/z"],
        }],
        "citations": ["https://invented.example.com/x"],
    }, context)
    blob = json.dumps(report)
    assert "invented.example.com" not in blob
    claim = report["claims"][0]
    assert claim["supporting_sources"] == ["https://www.dawn.com/news/1"]
    assert claim["contradicting_sources"] == []
    # One cited publisher: SUPPORTED downgraded, with the note.
    assert claim["status"] == "PARTLY SUPPORTED"
    assert report["status"] == "PARTLY SUPPORTED"
    assert "only one source" in claim["reason"].lower()
    assert len(_sentences(claim["reason"])) <= 2
    assert len(_sentences(report["explanation"])) <= 2


def test_deep_check_missing_evidence_claim_unverified():
    context = build_context(HEADLINE, BODY, ML,
                            {"state": "not_found", "trusted_matches": [],
                             "factcheck_matches": []})
    report = validate_report({
        "status": "CONTRADICTED",
        "explanation": "This is fake.",
        "claims": [{"claim": HEADLINE, "status": "CONTRADICTED",
                    "reason": "No reports exist, so it is false.",
                    "supporting_sources": [],
                    "contradicting_sources": []}],
        "citations": [],
    }, context)
    assert report["status"] == "UNVERIFIED"
    assert report["claims"][0]["status"] == "UNVERIFIED"
    assert "never fake" in report["claims"][0]["reason"]


def test_deep_check_cannot_upgrade_out_of_context():
    claim_report = verify_claims(
        "Breaking news: budget announced in Islamabad today", BODY,
        source={"publisher": "Example", "published_at": "2020-01-01"},
        search_fn=search_returning(
            [match("Dawn", "Budget announced in Islamabad",
                   "https://www.dawn.com/news/1")], []))
    context = build_context(HEADLINE, BODY, ML, EVIDENCE,
                            claim_verification=claim_report)
    report = validate_report({
        "status": "SUPPORTED",
        "explanation": "Dawn reports the budget.",
        "claims": [],
        "citations": ["https://www.dawn.com/news/1",
                      "https://www.sochfactcheck.com/budget"],
    }, context)
    assert report["status"] == "OUT OF CONTEXT"
