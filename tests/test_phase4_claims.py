"""Phase 4 claim-by-claim verification tests (mocked evidence)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.claims import (extract_claims, factcheck_verdict,  # noqa: E402
                        verify_claims)

HEADLINE = "Finance minister announces 500 billion rupees budget in Islamabad"
BODY = (
    "The finance minister announced a 500 billion rupees budget in "
    "Islamabad on Monday. The State Bank of Pakistan said inflation "
    "fell to 4.5 percent in December 2026. I think this is wonderful "
    "and everyone should celebrate. Did the minister resign yesterday?"
)


def match(source, title, url, relevance=0.9, debunks=False):
    return {"source": source, "title": title, "url": url,
            "published": "Mon, 15 Dec 2026 10:00:00 GMT",
            "snippet": title, "relevance": relevance,
            "debunks_claim": debunks, "kind": "trusted"}


def search_returning(trusted, factchecks, state="supported"):
    def search(headline, body, language_code="en",
               content_type="article"):
        return {"state": state, "trusted_matches": trusted,
                "factcheck_matches": factchecks}
    return search


def test_extract_claims_english_entities_opinion_question_filtered():
    claims = extract_claims(HEADLINE, BODY, "en")
    texts = [c["text"] for c in claims]
    assert any("500 billion" in t for t in texts)
    assert not any("wonderful" in t for t in texts)
    assert not any(t.endswith("?") for t in texts)
    first = claims[0]
    assert "Islamabad" in first["entities"]["locations"]
    assert "500" in first["entities"]["numbers"]
    assert first["claim_id"].startswith("c1-")


def test_extract_claims_urdu_and_punjabi_empty():
    urdu = ("حکومت نے اسلام آباد میں نئے بجٹ کا اعلان کیا ہے۔ "
            "وزیر خزانہ نے کہا کہ مہنگائی میں کمی آئی ہے۔")
    claims = extract_claims("", urdu, "ur")
    assert claims and claims[0]["language"] == "ur"
    assert extract_claims("headline", "body text here now", "pa") == []
    report = verify_claims("x", "y", language_code="pa")
    assert report["state"] == "not_searched"
    assert report["claims"] == []


def test_two_independent_sources_supported():
    trusted = [
        match("Dawn", "Finance minister announces budget in Islamabad",
              "https://www.dawn.com/news/1"),
        match("Geo News", "Budget announced by finance minister, "
              "inflation falls", "https://www.geo.tv/latest/2"),
    ]
    report = verify_claims(HEADLINE, BODY,
                           search_fn=search_returning(trusted, []))
    assert report["claims"]
    assert report["claims"][0]["status"] == "SUPPORTED"
    assert report["claims"][0]["independent_source_count"] == 2
    source = report["claims"][0]["supporting_evidence"][0]
    assert source["publisher"] and source["url"].startswith("https://")
    assert source["retrieved_at"]


def test_one_report_is_partly_not_proof_and_syndication_counts_once():
    copied = [
        match("Dawn", "Finance minister announces 500 billion budget",
              "https://www.dawn.com/news/1"),
        match("ARY News", "Finance minister announces 500 billion budget",
              "https://arynews.tv/budget"),
    ]
    report = verify_claims(HEADLINE, BODY,
                           search_fn=search_returning(copied, []))
    claim = report["claims"][0]
    assert claim["status"] == "PARTLY SUPPORTED"
    assert claim["independent_source_count"] == 1
    assert claim["supporting_evidence"][0]["syndicated_copies"] == 1


def test_debunk_contradicted_and_mixed_with_trusted():
    debunk = match("Soch Fact Check",
                   "Claim about 500 billion budget is false",
                   "https://www.sochfactcheck.com/budget",
                   debunks=True)
    debunk["kind"] = "factcheck"
    only = verify_claims(HEADLINE, BODY, search_fn=search_returning(
        [], [debunk], state="fact_check_found"))
    assert only["claims"][0]["status"] == "CONTRADICTED"
    assert only["claims"][0]["contradicting_evidence"]
    trusted = [match("Dawn", "Budget announced in Islamabad",
                     "https://www.dawn.com/news/1")]
    mixed = verify_claims(HEADLINE, BODY, search_fn=search_returning(
        trusted, [debunk], state="mixed"))
    assert mixed["claims"][0]["status"] == "MIXED EVIDENCE"


def test_factcheck_verdict_wording_misleading_partly_out_of_context():
    assert factcheck_verdict({"title": "Video is misleading",
                              "snippet": ""}) == "misleading"
    assert factcheck_verdict({"title": "Claim is partly true",
                              "snippet": ""}) == "partly"
    assert factcheck_verdict({"title": "Old video shared out of context",
                              "snippet": ""}) == "out_of_context"
    misleading = match("AFP Fact Check", "Budget claim is misleading",
                       "https://factcheck.afp.com/budget")
    report = verify_claims(HEADLINE, BODY, search_fn=search_returning(
        [], [misleading], state="fact_check_found"))
    assert report["claims"][0]["status"] == "MISLEADING"


def test_missing_evidence_unverified_unavailable_separate():
    missing = verify_claims(HEADLINE, BODY, search_fn=search_returning(
        [], [], state="not_found"))
    assert missing["claims"][0]["status"] == "UNVERIFIED"
    assert "UNVERIFIED, never fake" in \
        missing["claims"][0]["explanation"]
    down = verify_claims(HEADLINE, BODY, search_fn=search_returning(
        [], [], state="unavailable"))
    assert down["claims"][0]["status"] == "VERIFICATION UNAVAILABLE"


def test_old_news_out_of_context():
    debunk = match("Soch Fact Check",
                   "Old video shared out of context as breaking news",
                   "https://www.sochfactcheck.com/old", debunks=True)
    report = verify_claims(
        "Breaking news budget announced in Islamabad today", BODY,
        source={"publisher": "Example", "published_at": "2020-01-01"},
        search_fn=search_returning([], [debunk],
                                   state="fact_check_found"))
    assert report["claims"][0]["status"] == "OUT OF CONTEXT"
    assert report["publication_context"]["is_old"] is True


def test_api_predict_includes_claims_and_opt_out(monkeypatch):
    import app as app_module
    monkeypatch.setattr(
        app_module, "search_evidence",
        lambda *a, **k: {
            "state": "supported", "headline": "Supported",
            "summary": "x", "note": "n", "searched_with": "Google News",
            "trusted_matches": [
                match("Dawn", "Finance minister announces budget",
                      "https://www.dawn.com/news/1"),
                match("Geo News", "Inflation falls, budget announced",
                      "https://www.geo.tv/latest/2")],
            "factcheck_matches": []})
    client = app_module.create_app().test_client()
    data = client.post("/api/predict", json={
        "headline": HEADLINE, "text": BODY}).get_json()
    assert data["claim_verification"]["claim_count"] >= 1
    assert data["claim_verification"]["claims"][0]["status"] in {
        "SUPPORTED", "PARTLY SUPPORTED"}
    data2 = client.post("/api/predict", json={
        "headline": HEADLINE, "text": BODY,
        "claims": False}).get_json()
    assert "claim_verification" not in data2
    bad = client.post("/api/predict", json={
        "headline": HEADLINE, "text": BODY, "claims": "yes"})
    assert bad.status_code == 400
    only = client.post("/api/verify-claims", json={
        "headline": HEADLINE, "text": BODY}).get_json()
    assert only["overall_status"] in {
        "SUPPORTED", "PARTLY SUPPORTED", "MIXED EVIDENCE"}


def test_mongodb_claim_records_saved():
    from src.database import SignalLensDatabase
    from tests.test_database import FakeDB
    database = SignalLensDatabase(db=FakeDB())
    report = verify_claims(HEADLINE, BODY, search_fn=search_returning(
        [match("Dawn", "Budget announced", "https://www.dawn.com/1")],
        []))
    analysis_id = database.save_analysis(
        input_type="text", headline=HEADLINE, text=BODY,
        result={"language": {"name": "English", "code": "en"},
                "prediction": "REAL", "verdict": "Real News",
                "confidence": 0.9, "probabilities": {"real": 0.9}},
        evidence={"state": "supported", "claim": HEADLINE,
                  "trusted_matches": [], "factcheck_matches": []},
        claim_verification=report)
    assert analysis_id
    detail = database.get_analysis(analysis_id)
    extracted = [c for c in detail["claims"]
                 if c.get("claim_type") == "extracted_claim"]
    assert extracted
    assert extracted[0]["verification_status"]
    assert any(e.get("claim_key") for e in detail["evidence"])


def test_crewai_context_reuses_claims():
    from src.deep_check import build_context
    report = verify_claims(HEADLINE, BODY, search_fn=search_returning(
        [match("Dawn", "Budget announced", "https://www.dawn.com/1")],
        []))
    context = build_context(
        HEADLINE, BODY,
        {"language": {"name": "English"}, "verdict": "Real News",
         "leaning": "REAL", "confidence_percent": 90},
        {"state": "supported", "trusted_matches": [],
         "factcheck_matches": []},
        claim_verification=report)
    assert context["claim_verification"]["claims"]
    assert "https://www.dawn.com/1" in {
        m["url"] for m in context["retrieved_sources"]}
