"""Evidence-search tests with mocked RSS responses (no live network).

Run: python -m pytest -q
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from src import evidence as ev  # noqa: E402


@pytest.fixture(autouse=True)
def clear_evidence_cache():
    ev._cache.clear()
    yield
    ev._cache.clear()


def rss(items):
    body = "".join(
        "<item><title>{title}</title><link>{link}</link>"
        "<pubDate>Mon, 15 Dec 2026 10:00:00 GMT</pubDate>"
        "<description>{desc}</description><source>{source}</source></item>"
        .format(**item)
        for item in items)
    return f'<?xml version="1.0"?><rss version="2.0"><channel>{body}</channel></rss>'.encode()


CLAIM_HEADLINE = "Pakistani astronaut Zeeshan Ali praying in space station"
CLAIM_BODY = ("Images show Pakistani astronaut Zeeshan Ali offered namaz in "
              "China Tiangong Space Station, people shared the photos "
              "online saying he prayed in space.")

SOCH_DEBUNK = {
    "title": "Images of Pakistani astronaut Zeeshan Ali praying in space are AI-generated",
    "link": "https://www.sochfactcheck.com/images-of-pakistani-astronaut-zeeshan-ali",
    "desc": "Claim: Zeeshan Ali offered namaz in Tiangong Space Station. Fact: AI-generated.",
    "source": "Soch Fact Check",
}
DAWN_REPORT = {
    "title": "Pakistani astronaut Zeeshan Ali reaches Tiangong space station",
    "link": "https://www.dawn.com/news/1234567",
    "desc": "Zeeshan Ali arrived at the Tiangong space station on Monday.",
    "source": "Dawn",
}
ARY_REPORT = {
    "title": "Zeeshan Ali becomes first Pakistani astronaut aboard Tiangong station",
    "link": "https://arynews.tv/zeeshan-ali-tiangong",
    "desc": "Pakistani astronaut Zeeshan Ali boarded the Tiangong space station.",
    "source": "ARY News",
}
GEO_NEWS_NOT_FACTCHECK = {
    "title": "Pakistani astronaut Zeeshan Ali returns to Earth after space mission",
    "link": "https://www.geo.tv/latest/999-zeeshan-ali-returns",
    "desc": "Zeeshan Ali returned from the Tiangong space station.",
    "source": "Geo News",
}
GENERIC_MATCH = {
    "title": "Anchorage mayor resigns over texting scandal with reporter",
    "link": "https://www.reuters.com/world/us/anchorage-mayor",
    "desc": "The mayor resigns after a scandal on Tuesday.",
    "source": "Reuters",
}


def fetcher_for(trusted_items, factcheck_items):
    def fetch(url):
        if "sochfactcheck" in url or "factcheck.afp" in url:
            return rss(factcheck_items)
        return rss(trusted_items)
    return fetch


def test_extract_claim_terms_include_entities():
    info = ev.extract_claim(CLAIM_HEADLINE, CLAIM_BODY)
    assert "Zeeshan Ali" in info["entities"]
    assert len(info["terms"]) >= 3
    assert len(" ".join(info["terms"])) <= 400


def test_parse_rss_strips_html_and_unsafe_links():
    items = ev.parse_rss(rss([
        DAWN_REPORT,
        {"title": "Bad link", "link": "javascript:alert(1)",
         "desc": "x", "source": "Dawn"},
    ]))
    assert len(items) == 1
    assert items[0]["source"] == "Dawn"


def test_debunk_plus_trusted_is_mixed():
    result = ev.search_evidence(
        CLAIM_HEADLINE, CLAIM_BODY,
        fetcher=fetcher_for([DAWN_REPORT], [SOCH_DEBUNK]))
    assert result["state"] == "mixed"
    assert result["factcheck_matches"][0]["debunks_claim"] is True
    assert result["trusted_matches"][0]["source"] == "Dawn"


def test_debunk_only_is_fact_check_found():
    result = ev.search_evidence(
        CLAIM_HEADLINE, CLAIM_BODY,
        fetcher=fetcher_for([], [SOCH_DEBUNK]))
    assert result["state"] == "fact_check_found"
    assert "debunked" in result["headline"]


def test_two_trusted_outlets_supported():
    result = ev.search_evidence(
        CLAIM_HEADLINE, CLAIM_BODY,
        fetcher=fetcher_for([DAWN_REPORT, ARY_REPORT], []))
    assert result["state"] == "supported"
    assert result["trusted_outlet_count"] == 2


def test_geo_news_is_not_labelled_fact_check():
    # Ordinary Geo news found by the fact-check query must not be
    # presented as a Geo Fact Check.
    result = ev.search_evidence(
        CLAIM_HEADLINE, CLAIM_BODY,
        fetcher=fetcher_for([], [GEO_NEWS_NOT_FACTCHECK]))
    assert result["factcheck_matches"] == []
    assert result["state"] == "not_found"


def test_generic_words_do_not_match():
    result = ev.search_evidence(
        "Zqxwv Blorple mayor resigns after moon cheese scandal",
        "The mayor of Zqxwv Blorple resigned on Tuesday after the moon "
        "cheese scandal involving 47 purple elephants in the town square.",
        fetcher=fetcher_for([GENERIC_MATCH], [GENERIC_MATCH]))
    assert result["state"] == "not_found"
    assert result["trusted_matches"] == []


def test_search_failure_degrades_gracefully():
    def broken(url):
        raise OSError("network down")
    result = ev.search_evidence(CLAIM_HEADLINE, CLAIM_BODY, fetcher=broken)
    assert result["state"] == "unavailable"
    assert "still stands" in result["summary"]


def test_punjabi_not_searched_and_no_script_echo():
    result = ev.search_evidence("headline", "body", language_code="pa")
    assert result["state"] == "not_searched"
    assert result["query_terms"] == []


def test_api_evidence_field_and_opt_out(monkeypatch):
    import app as app_module
    monkeypatch.setattr(
        app_module, "search_evidence",
        lambda *a, **k: {"state": "not_found", "headline": "No matching report found",
                         "summary": "x", "trusted_matches": [],
                         "factcheck_matches": [], "note": "n",
                         "searched_with": "Google News"})
    client = app_module.create_app().test_client()
    text = ("The finance minister told parliament on Monday that the budget "
            "deficit narrowed during the last quarter, according to official "
            "figures released by the statistics bureau in the capital city.")
    data = client.post("/api/predict", json={"text": text}).get_json()
    assert data["evidence"]["state"] == "not_found"
    # ML verdict is untouched by evidence.
    assert data["prediction"] in {"REAL", "FAKE"}
    data2 = client.post(
        "/api/predict", json={"text": text, "evidence": False}).get_json()
    assert "evidence" not in data2
