"""CrewAI answer-quality guards: evidence-first, no invented
facts/links, unsupported verdicts downgraded deterministically.
CrewAI/provider are mocked; no live provider is claimed, and no
answer is ever presented as perfect or 100%."""
import json
from pathlib import Path

from src.deep_check import build_context, build_final_answer, \
    validate_report

ROOT = Path(__file__).resolve().parent.parent
JS = (ROOT / "static" / "js" / "app.js").read_text(encoding="utf-8")

ML = {"verdict": "Uncertain — verify", "leaning": "FAKE",
      "confidence_percent": 92.1,
      "language": {"name": "English", "code": "en"}}
TEXT = ("The scheme allocates 100,000 electric bikes with a "
        "PKR 90,000 subsidy for students in Punjab.")


def _evidence():
    return {"state": "supported", "headline": "Supported",
            "summary": "Matching reports found.",
            "official_matches": [{
                "url": "https://bikes.punjab.gov.pk/notice",
                "title": "E-Bike Scheme notice",
                "publisher": "Punjab Government",
                "domain": "bikes.punjab.gov.pk",
                "source_type": "official", "published": "2026-12-01"}],
            "factcheck_matches": [],
            "trusted_matches": [{
                "url": "https://www.dawn.com/news/1",
                "title": "Scheme details reported", "publisher": "Dawn",
                "domain": "dawn.com", "source_type": "trusted news",
                "published": "2026-12-02"}]}


def _context(claims=None):
    return build_context("", TEXT, ML, _evidence(),
                         claim_verification=claims)


def test_invented_urls_stripped_and_certainty_scrubbed():
    context = _context()
    report = validate_report({
        "status": "SUPPORTED",
        "explanation": ("This is 100% correct and guaranteed. "
                        "See https://invented.example/story"),
        "claims": [{"claim": TEXT, "status": "SUPPORTED",
                    "reason": "Proven true, see "
                              "https://invented.example/x",
                    "supporting_sources": [
                        "https://invented.example/x",
                        "https://bikes.punjab.gov.pk/notice",
                        "https://www.dawn.com/news/1"],
                    "contradicting_sources": []}],
        "citations": ["https://invented.example/story",
                      "https://bikes.punjab.gov.pk/notice",
                      "https://www.dawn.com/news/1"],
    }, context)
    blob = json.dumps(report)
    assert "invented.example" not in blob
    assert "100%" not in report["explanation"]
    assert "guaranteed" not in report["explanation"].lower()
    assert report["status"] == "SUPPORTED"  # two independent cited


def test_one_source_supported_downgraded_to_partly():
    context = _context()
    report = validate_report({
        "status": "SUPPORTED", "explanation": "One report matches.",
        "claims": [{"claim": TEXT, "status": "SUPPORTED",
                    "reason": "One report matches.",
                    "supporting_sources": ["https://www.dawn.com/news/1"],
                    "contradicting_sources": []}],
        "citations": ["https://www.dawn.com/news/1"],
    }, context)
    assert report["status"] == "PARTLY SUPPORTED"
    assert report["claims"][0]["status"] == "PARTLY SUPPORTED"
    assert "only one source" in report["claims"][0]["reason"].lower()


def test_no_citations_means_unverified_never_fake():
    context = _context()
    report = validate_report({
        "status": "CONTRADICTED", "explanation": "Agents think fake.",
        "claims": [{"claim": TEXT, "status": "CONTRADICTED",
                    "reason": "No source cited.",
                    "supporting_sources": [],
                    "contradicting_sources": []}],
        "citations": [],
    }, context)
    assert report["status"] == "UNVERIFIED"
    assert report["claims"][0]["status"] == "UNVERIFIED"
    assert "never fake" in report["claims"][0]["reason"]


def test_contradicted_needs_retrieved_factcheck():
    context = _context()
    report = validate_report({
        "status": "CONTRADICTED", "explanation": "Contradicted.",
        "claims": [{"claim": TEXT, "status": "CONTRADICTED",
                    "reason": "News report disagrees.",
                    "supporting_sources": [],
                    "contradicting_sources": ["https://www.dawn.com/news/1"]}],
        "citations": ["https://www.dawn.com/news/1"],
    }, context)
    assert report["status"] != "CONTRADICTED"
    assert report["claims"][0]["status"] != "CONTRADICTED"


def test_deterministic_out_of_context_cannot_be_upgraded():
    claims = {"overall_status": "OUT OF CONTEXT", "claims": [{
        "claim": TEXT, "status": "OUT OF CONTEXT",
        "reason": "Old event presented as new.",
        "supporting_evidence": [], "contradicting_evidence": [],
        "factcheck_evidence": []}]}
    context = _context(claims)
    report = validate_report({
        "status": "SUPPORTED", "explanation": "Looks supported.",
        "claims": [{"claim": TEXT, "status": "SUPPORTED",
                    "reason": "Reports match.",
                    "supporting_sources": [
                        "https://bikes.punjab.gov.pk/notice",
                        "https://www.dawn.com/news/1"],
                    "contradicting_sources": []}],
        "citations": ["https://bikes.punjab.gov.pk/notice",
                      "https://www.dawn.com/news/1"],
    }, context)
    assert report["claims"][0]["status"] == "OUT OF CONTEXT"
    assert report["status"] == "OUT OF CONTEXT"


def test_overall_must_agree_with_claim_table():
    context = _context()
    report = validate_report({
        "status": "SUPPORTED", "explanation": "Supported.",
        "claims": [{"claim": TEXT, "status": "UNVERIFIED",
                    "reason": "No source.",
                    "supporting_sources": [],
                    "contradicting_sources": []}],
        "citations": ["https://bikes.punjab.gov.pk/notice",
                      "https://www.dawn.com/news/1"],
    }, context)
    assert report["status"] == "PARTLY SUPPORTED"


def test_final_answer_structure_sources_dates_unknowns():
    context = _context()
    report = validate_report({
        "status": "SUPPORTED", "explanation": "Two reports match.",
        "claims": [{"claim": TEXT, "status": "SUPPORTED",
                    "reason": "Official and trusted reports match.",
                    "supporting_sources": [
                        "https://bikes.punjab.gov.pk/notice",
                        "https://www.dawn.com/news/1"],
                    "contradicting_sources": []}],
        "citations": ["https://bikes.punjab.gov.pk/notice",
                      "https://www.dawn.com/news/1"],
    }, context)
    answer = build_final_answer(report, context)
    assert answer["structure"] == [
        "Verdict", "Why", "Claim check", "Sources",
        "Background information", "Where data was collected",
        "Model scores",
        "What is still unknown"]
    claim = answer["claims_table"][0]
    details = claim["supporting_sources"]
    assert [d["domain"] for d in details] == [
        "bikes.punjab.gov.pk", "dawn.com"]
    assert details[0]["published"] == "2026-12-01"
    assert details[0]["source_type"] == "official"
    assert answer["sources_used"]["official"][0]["url"] == \
        "https://bikes.punjab.gov.pk/notice"
    assert answer["what_is_still_unknown"]
    assert "never 100%" in answer["what_is_still_unknown"][-1]
    assert "not proof" in answer["model_scores"]["note"]


def test_ui_final_answer_sections_in_order():
    final = JS[JS.index("function renderDeepFinalAnswer"):]
    order = [final.index(marker) for marker in [
        '"Why"', '"Claim check"', '"Sources used"',
        '"Model pattern scores"', '"What is still unknown"']]
    assert order == sorted(order)
    assert "supporting_sources" in final
    assert "contradicting_sources" in final
