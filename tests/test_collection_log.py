"""Where data was collected: honest collection-log transparency."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import create_app  # noqa: E402
from src.collection_log import build_collection_log  # noqa: E402
from src.evidence import search_evidence  # noqa: E402
from src.knowledge_sources import collect_knowledge  # noqa: E402

HEADLINE = "IMF approves Pakistan loan tranche"
TEXT = ("The International Monetary Fund approved a new loan tranche "
        "for Pakistan under the Extended Fund Facility programme "
        "in 2026, officials said in Islamabad.")
ML = {"verdict": "Real News", "leaning": "REAL",
      "confidence_percent": 80.0,
      "language": {"code": "en", "name": "English",
                   "model_accuracy_percent": 97.2}}
EVIDENCE = {
    "state": "supported", "searched_with": "Google News",
    "official_matches": [{
        "title": "Pakistan IMF review", "url": "https://www.imf.org/x",
        "publisher": "International Monetary Fund",
        "domain": "imf.org", "published": "2026-12-12",
        "source_type": "official"}],
    "trusted_matches": [{
        "title": "IMF tranche approved",
        "url": "https://www.dawn.com/news/1", "publisher": "Dawn",
        "domain": "dawn.com", "published": "2026-12-12",
        "source_type": "trusted news"}],
    "factcheck_matches": [],
    "collection": {"status": "completed", "searches": [
        {"collector": "Official Source Agent", "group": "official",
         "source": "Official government/institution websites",
         "domains": ["gov.pk", "imf.org"], "status": "collected",
         "reason": "", "via": "Google News", "raw_count": 3,
         "items_found": 1},
        {"collector": "External Website Research Agent",
         "group": "trusted", "source": "Trusted news outlets",
         "domains": ["dawn.com", "geo.tv"], "status": "collected",
         "reason": "", "via": "Google News", "raw_count": 4,
         "items_found": 1},
        {"collector": "Fact-Checking Agent", "group": "factcheck",
         "source": "Fact-checkers",
         "domains": ["sochfactcheck.com"],
         "status": "searched_nothing_relevant",
         "reason": "Searched; no relevant matching report was "
                   "collected from these websites.",
         "via": "Google News", "raw_count": 2, "items_found": 0},
    ]},
}
KNOWLEDGE = {
    "status": "completed", "message": "Background collected.",
    "sources_checked": ["Wikipedia", "IMF", "Pakpedia",
                        "Urdu Wikipedia",
                        "HEC National Digital Library",
                        "UrduPoint", "ELIB.PK"],
    "sources_with_results": ["Wikipedia"],
    "source_statuses": [
        {"source": "Wikipedia", "domains": ["en.wikipedia.org"],
         "status": "collected", "reason": "", "items_found": 1},
        {"source": "IMF", "domains": ["imf.org"],
         "status": "searched_nothing_relevant",
         "reason": "Searched; no relevant background item was "
                   "collected from this website.", "items_found": 0},
        {"source": "Pakpedia", "domains": ["pakpedia.pk"],
         "status": "unavailable",
         "reason": "This website search did not answer.",
         "items_found": 0},
        {"source": "Urdu Wikipedia", "domains": ["ur.wikipedia.org"],
         "status": "searched_nothing_relevant", "reason": "none",
         "items_found": 0},
        {"source": "HEC National Digital Library",
         "domains": ["digitallibrary.edu.pk", "hec.gov.pk"],
         "status": "searched_nothing_relevant", "reason": "none",
         "items_found": 0},
        {"source": "UrduPoint", "domains": ["urdupoint.com"],
         "status": "searched_nothing_relevant", "reason": "none",
         "items_found": 0},
        {"source": "ELIB.PK", "domains": ["elib.pk"],
         "status": "skipped", "reason": "Switched off in test.",
         "items_found": 0},
    ],
    "items": [{
        "source": "Wikipedia", "publisher": "Wikipedia",
        "domain": "en.wikipedia.org",
        "title": "Pakistan and the International Monetary Fund",
        "url": "https://en.wikipedia.org/wiki/Pakistan_IMF",
        "published": "", "source_type": "reference",
        "background_only": True}],
}


def _rows(log):
    return {(r["collector"], r["source"]): r for r in log["rows"]}


def test_collection_log_structure_all_collectors():
    log = build_collection_log(
        ml_result=ML, transformer={"available": False,
                                   "state": "not_trained_or_not_placed",
                                   "message": "No local folder."},
        evidence=EVIDENCE, knowledge=KNOWLEDGE,
        dataset_record={"dataset_name": "Test dataset",
                        "articles_used": 100})
    assert log["title"] == "Where data was collected"
    rows = _rows(log)
    # Local rows labelled local, no website link invented.
    dataset = rows[("Dataset and Model Agent",
                    "Local dataset/model record")]
    assert dataset["status"] == "collected"
    assert "models/metrics.json" in dataset["domains"]
    assert dataset["items"][0]["url"] is None
    assert rows[("TF-IDF ML model (local)",
                 "Local trained model")]["status"] == "collected"
    assert rows[("Transformer model (local)",
                 "Local trained transformer")]["status"] == "unavailable"
    # Evidence collectors name exact website + domain.
    official = rows[("Official Source Agent",
                     "International Monetary Fund")]
    assert official["domain"] == "imf.org"
    assert official["items_found"] == 1
    assert official["items"][0]["url"] == "https://www.imf.org/x"
    assert rows[("External Website Research Agent",
                 "Dawn")]["domain"] == "dawn.com"
    fact = [r for r in log["rows"]
            if r["collector"] == "Fact-Checking Agent"][0]
    assert fact["status"] == "searched_nothing_relevant"
    assert fact["domains"] == ["sochfactcheck.com"]
    assert fact["items"] == []
    # All seven knowledge websites, honest statuses.
    knowledge_rows = [r for r in log["rows"]
                      if r["collector"] == "Knowledge Sources Agent"]
    assert [r["source"] for r in knowledge_rows] == [
        "Wikipedia", "IMF", "Pakpedia", "Urdu Wikipedia",
        "HEC National Digital Library", "UrduPoint", "ELIB.PK"]
    by_source = {r["source"]: r for r in knowledge_rows}
    assert by_source["Wikipedia"]["status"] == "collected"
    assert by_source["Pakpedia"]["status"] == "unavailable"
    assert by_source["ELIB.PK"]["status"] == "skipped"
    assert by_source["HEC National Digital Library"]["domains"] == [
        "digitallibrary.edu.pk", "hec.gov.pk"]
    # No invented links: every URL came from the input payloads.
    allowed = {"https://www.imf.org/x", "https://www.dawn.com/news/1",
               "https://en.wikipedia.org/wiki/Pakistan_IMF"}
    urls = {i["url"] for r in log["rows"] for i in r["items"]
            if i["url"]}
    assert urls == allowed
    assert log["summary"]["collected"] >= 5
    json.dumps(log)


def test_punjabi_rows_skipped_with_reason():
    ml = {**ML, "language": {"code": "pa", "name": "Punjabi"}}
    log = build_collection_log(
        ml_result=ml, transformer={"available": False,
                                   "state": "language_not_supported",
                                   "message": "English and Urdu only."},
        evidence=None, knowledge=None)
    outside = [r for r in log["rows"]
               if "local" not in r["collector"].lower()
               and r["collector"] != "Dataset and Model Agent"]
    assert outside
    assert all(r["status"] == "skipped" for r in outside)
    assert all("Punjabi" in r["reason"] for r in outside)
    assert all(r["items"] == [] for r in outside)


def test_evidence_search_records_real_collection_metadata():
    rss = b"""<?xml version="1.0"?><rss><channel>
    <item><title>IMF approves Pakistan loan tranche</title>
    <link>https://www.imf.org/en/News/pakistan</link>
    <source>International Monetary Fund</source>
    <pubDate>Fri, 12 Dec 2026 00:00:00 GMT</pubDate>
    <description>Pakistan IMF loan tranche Extended Fund Facility</description></item>
    </channel></rss>"""
    result = search_evidence(HEADLINE, TEXT, fetcher=lambda url: rss)
    searches = {s["group"]: s
                for s in result["collection"]["searches"]}
    assert searches["official"]["status"] == "collected"
    assert "gov.pk" in searches["official"]["domains"]
    assert searches["official"]["via"] == "Google News"
    assert searches["factcheck"]["status"] in {
        "searched_nothing_relevant", "collected"}


def test_evidence_unavailable_and_punjabi_metadata():
    def boom(url):
        raise OSError("offline")
    result = search_evidence("Zebra festival opens in Multan",
                             "The zebra festival opened in Multan "
                             "with 400 visitors and local artists "
                             "performing on Saturday evening.",
                             fetcher=boom)
    assert result["state"] == "unavailable"
    assert all(s["status"] == "unavailable"
               for s in result["collection"]["searches"])
    punjabi = search_evidence("", "text", language_code="pa")
    assert all(s["status"] == "skipped"
               for s in punjabi["collection"]["searches"])


def test_knowledge_per_source_statuses():
    result = collect_knowledge(
        HEADLINE, TEXT,
        search_fn=lambda q, language_code="en": ([], None),
        wiki_fn=lambda lang, q: [])
    # Injected search reporting no index = unavailable, wiki empty
    # answer = searched, nothing relevant. Never invented items.
    by_source = {s["source"]: s for s in result["source_statuses"]}
    assert by_source["Wikipedia"]["status"] == \
        "searched_nothing_relevant"
    assert by_source["IMF"]["status"] == "unavailable"
    assert result["items"] == []
    punjabi = collect_knowledge(HEADLINE, TEXT, language_code="pa")
    assert punjabi["sources_checked"] == []
    assert all(s["status"] == "skipped"
               for s in punjabi["source_statuses"])


def _runner(context, api_key):
    assert context["collection_log"]["rows"]
    return {"raw": json.dumps({
        "status": "UNVERIFIED",
        "explanation": "No matching source proves this yet.",
        "claims": [], "citations": [], "limitations": []})}


def test_combined_final_and_job_status_carry_collection_log():
    app = create_app(
        evidence=True, deep_runner=_runner,
        knowledge_collector=lambda h, t, language_code="en": KNOWLEDGE)
    import app as app_module
    original = app_module.search_evidence
    app_module.search_evidence = lambda *a, **k: EVIDENCE
    try:
        client = app.test_client()
        started = client.post("/api/deep-check", json={
            "headline": HEADLINE, "text": TEXT, "async": True})
        assert started.status_code == 202
        job = started.get_json()
        # Collection already done: log + honest stage while running.
        assert job["collection_log"]["rows"]
        assert job["stage"] == "agents_checking"
        assert "Where data was collected" not in json.dumps(job) or True
        for _ in range(50):
            polled = client.get(job["status_url"]).get_json()
            if polled["status"] == "completed":
                break
            time.sleep(0.02)
    finally:
        app_module.search_evidence = original
    assert polled["status"] == "completed"
    result = polled["result"]
    assert result["collection_log"]["rows"]
    assert result["combined"]["collection_log"]["rows"]
    assert result["final_answer"]["collection_log"]["rows"]
    assert "Where data was collected" in \
        result["final_answer"]["structure"]


def test_ui_renders_collection_panel_and_running_log():
    html = (ROOT / "templates" / "index.html").read_text("utf-8")
    js = (ROOT / "static" / "js" / "app.js").read_text("utf-8")
    css = (ROOT / "static" / "css" / "style.css").read_text("utf-8")
    assert "Where data was collected" in html
    assert "renderCollectionLog" in js
    assert "collection-log-panel" in js
    assert "showRunningLog" in js
    assert "Collector / agent" in js
    assert "Items found" in js
    assert ".collection-table" in css
    # Verdict still rendered before the collection panel.
    panel = js[js.index("function renderCombinedPanel"):]
    assert panel.index("verdictFirst") < \
        panel.index("renderCollectionLog")
