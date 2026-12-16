"""Knowledge Sources Agent: mocked collection, honest classes."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import create_app  # noqa: E402
from src.combined import fallback_final_answer  # noqa: E402
from src.deep_check import AGENT_NAMES, run_deep_check  # noqa: E402
from src.knowledge_sources import KNOWLEDGE_SOURCES, collect_knowledge  # noqa: E402

HEADLINE = "IMF approves Pakistan loan tranche"
TEXT = ("The International Monetary Fund approved a new loan tranche "
        "for Pakistan under the Extended Fund Facility programme "
        "in 2026, officials said in Islamabad.")


def _wiki(lang, query):
    if lang == "en":
        return [{"title": "Pakistan and the International Monetary Fund",
                 "url": "https://en.wikipedia.org/wiki/Pakistan_and_the_"
                        "International_Monetary_Fund",
                 "source": "", "published": "",
                 "snippet": "Pakistan IMF loan programme history and "
                            "Extended Fund Facility background."}]
    return [{"title": "Pakistan IMF",
             "url": "https://ur.wikipedia.org/wiki/Pakistan_IMF",
             "source": "", "published": "",
             "snippet": "Pakistan IMF loan programme background."}]


def _search(query, language_code="en"):
    def item(title, url, source):
        return {"title": title, "url": url, "source": source,
                "published": "2026-12-12",
                "snippet": "Pakistan IMF loan tranche Extended Fund "
                           "Facility programme."}
    if "site:imf.org" in query:
        return [item("Pakistan IMF Extended Fund Facility review",
                     "https://www.imf.org/en/News/pakistan-review",
                     "International Monetary Fund | IMF")], "Google News"
    if "site:pakpedia.pk" in query:
        return [item("Pakistan IMF programme",
                     "https://www.pakpedia.pk/pakistan-imf/",
                     "Pakpedia")], "Google News"
    if "digitallibrary" in query:
        return [item("Pakistan IMF research resources",
                     "https://digitallibrary.edu.pk/resources",
                     "Higher Education Commission")], "Google News"
    if "site:urdupoint.com" in query:
        return [item("IMF approves Pakistan tranche",
                     "https://www.urdupoint.com/en/pakistan/imf.html",
                     "UrduPoint")], "Google News"
    if "site:elib.pk" in query:
        return [item("Pakistan IMF loan studies",
                     "https://elib.pk/articles/pakistan-imf",
                     "ELIB.PK")], "Google News"
    return [], None


def test_collects_each_source_with_honest_classification():
    result = collect_knowledge(HEADLINE, TEXT, search_fn=_search,
                               wiki_fn=_wiki)
    assert result["status"] == "completed"
    by_source = {i["source"]: i for i in result["items"]}
    assert set(by_source) == {
        "Wikipedia", "IMF", "Pakpedia", "Urdu Wikipedia",
        "HEC National Digital Library", "UrduPoint", "ELIB.PK"}
    assert by_source["IMF"]["source_type"] == "official"
    assert by_source["HEC National Digital Library"]["source_type"] \
        == "official"
    assert by_source["Wikipedia"]["source_type"] == "reference"
    assert by_source["Wikipedia"]["background_only"] is True
    assert by_source["Pakpedia"]["background_only"] is True
    assert by_source["UrduPoint"]["source_type"] == "trusted news"
    assert by_source["ELIB.PK"]["source_type"] == "library"
    assert by_source["ELIB.PK"]["background_only"] is True
    assert "metadata" in by_source[
        "HEC National Digital Library"]["classification_note"]


def test_wrong_domain_and_irrelevant_items_dropped():
    def bad_search(query, language_code="en"):
        return [{"title": "Pakistan IMF loan",
                 "url": "https://example.com/pakistan-imf",
                 "source": "Example", "published": "",
                 "snippet": "Pakistan IMF loan tranche."}], "Google News"
    result = collect_knowledge(HEADLINE, TEXT, search_fn=bad_search,
                               wiki_fn=lambda lang, q: [])
    assert result["items"] == []
    assert result["status"] == "not_found"


def test_collection_failure_is_honest_unavailable():
    def boom(*args, **kwargs):
        raise RuntimeError("offline")
    result = collect_knowledge(HEADLINE, TEXT, search_fn=boom,
                               wiki_fn=boom)
    assert result["status"] in {"not_found", "unavailable"}
    assert result["items"] == []


def test_twelve_agents_including_knowledge_sources():
    assert len(AGENT_NAMES) == 12
    assert "Knowledge Sources Agent" in AGENT_NAMES
    assert AGENT_NAMES[-1] == "Final Editor Agent"
    assert [s["name"] for s in KNOWLEDGE_SOURCES] == [
        "Wikipedia", "IMF", "Pakpedia", "Urdu Wikipedia",
        "HEC National Digital Library", "UrduPoint", "ELIB.PK"]


ML = {"verdict": "Real News", "leaning": "REAL",
      "confidence_percent": 80.0,
      "language": {"code": "en", "name": "English",
                   "model_accuracy_percent": 97.2}}


def test_background_section_and_reference_cannot_support_alone():
    knowledge = collect_knowledge(HEADLINE, TEXT, search_fn=_search,
                                  wiki_fn=_wiki)
    wiki_url = next(i["url"] for i in knowledge["items"]
                    if i["source"] == "Wikipedia")

    def runner(context, api_key):
        assert context["knowledge_sources"]["items"]
        return {"raw": json.dumps({
            "status": "SUPPORTED",
            "explanation": "Wikipedia background supports it.",
            "claims": [{"claim": "IMF approved a Pakistan tranche",
                        "status": "SUPPORTED",
                        "reason": "Background page says so.",
                        "supporting_sources": [wiki_url],
                        "contradicting_sources": []}],
            "citations": [wiki_url], "limitations": []})}

    result = run_deep_check(HEADLINE, TEXT, ML, {"state": "not_found"},
                            runner=runner, knowledge=knowledge)
    answer = result["final_answer"]
    assert answer["background_information"]["items"]
    assert "Background information" in answer["structure"]
    # Reference background alone never flips verdict to supported.
    assert answer["verdict"] == "UNVERIFIED"
    assert len(answer["agents_worked_together"]) == 12


def test_fallback_answer_keeps_background_when_crewai_blocked():
    knowledge = collect_knowledge(HEADLINE, TEXT, search_fn=_search,
                                  wiki_fn=_wiki)
    answer = fallback_final_answer(
        {"status": "unverified"}, None, None,
        {"message": "CrewAI blocked"}, knowledge=knowledge)
    assert answer["background_information"]["items"]
    assert answer["verdict"] == "UNVERIFIED"


def test_app_combined_failure_shows_background_and_10_agents():
    knowledge = collect_knowledge(HEADLINE, TEXT, search_fn=_search,
                                  wiki_fn=_wiki)
    app = create_app(
        evidence=True,
        knowledge_collector=lambda h, t, language_code="en": knowledge)
    # Avoid live evidence search in this unit test.
    import app as app_module
    original = app_module.search_evidence
    app_module.search_evidence = lambda *a, **k: {
        "state": "not_found", "headline": "No matching report found",
        "summary": "", "official_matches": [], "trusted_matches": [],
        "factcheck_matches": [], "independent_source_count": 0}
    try:
        client = app.test_client()
        response = client.post("/api/deep-check", json={
            "headline": HEADLINE, "text": TEXT})
    finally:
        app_module.search_evidence = original
    data = response.get_json()
    combined = data["combined"]
    assert combined["crewai"]["agent_count"] == 12
    assert combined["knowledge_sources"]["items"]
    assert data["final_answer"]["background_information"]["items"]


def test_ui_shows_12_agents_and_background_section():
    html = (ROOT / "templates" / "index.html").read_text("utf-8")
    js = (ROOT / "static" / "js" / "app.js").read_text("utf-8")
    assert "CrewAI 12 agents" in html
    assert "Knowledge Sources Agent" in html
    assert "4. CrewAI 12 agents" in js
    assert "Background information" in js
    for name in ("Wikipedia", "Pakpedia", "Urdu Wikipedia",
                 "HEC National Digital Library", "UrduPoint",
                 "ELIB.PK"):
        assert name in js or name in html
