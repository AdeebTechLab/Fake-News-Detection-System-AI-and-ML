"""One-final-answer Deep Check: twelve specialist agents, official
sources preferred, different websites deduplicated, no repeated
per-agent answers in the UI.  CrewAI/LLM/network are mocked."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import evidence as ev  # noqa: E402
from src.deep_check import (AGENT_NAMES, AGENT_ROLES, build_context,  # noqa: E402
                            dataset_and_model_record, run_deep_check)

ROOT = Path(__file__).resolve().parent.parent
TEXT = ("The finance minister told parliament on Monday that the budget "
        "deficit narrowed during the last quarter, according to official "
        "figures released by the statistics bureau. Economists said tax "
        "revenue rose while public spending remained broadly unchanged.")
ML = {"verdict": "Real News", "leaning": "REAL",
      "confidence_percent": 88.0, "model_name": "Logistic Regression",
      "language": {"code": "en", "name": "English",
                   "model_accuracy_percent": 97.2}}
EVIDENCE = {
    "state": "supported",
    "official_matches": [
        {"source": "Ministry of Finance",
         "title": "Budget deficit narrows in quarter",
         "url": "https://finance.gov.pk/news/1", "published": "today",
         "snippet": "Deficit narrowed.", "relevance": 0.9}],
    "trusted_matches": [
        # Same report copied by Dawn: must deduplicate, official kept.
        {"source": "Dawn", "title": "Budget deficit narrows in quarter",
         "url": "https://www.dawn.com/news/123", "published": "today",
         "snippet": "Deficit narrowed.", "relevance": 0.95},
        {"source": "Geo News", "title": "Deficit falls as revenue rises",
         "url": "https://www.geo.tv/latest/456", "published": "today",
         "snippet": "Figures released.", "relevance": 0.8}],
    "factcheck_matches": [],
}


def _runner(report):
    def run(context, api_key):
        run.context = context
        return {"raw": json.dumps(report),
                "agent_steps": [{"agent": n,
                                 "summary": "SECRET AGENT ANSWER"}
                                for n in AGENT_NAMES]}
    return run


def test_twelve_agents_with_different_jobs():
    assert len(AGENT_NAMES) == 12
    assert len({role["job"] for role in AGENT_ROLES}) == 12
    for expected in ("Dataset and Model Agent", "Official Source Agent",
                     "External Website Research Agent",
                     "Date and Old News Agent",
                     "Contradiction and Mixed Evidence Agent",
                     "Final Editor Agent"):
        assert expected in AGENT_NAMES


def test_official_preferred_and_copies_deduplicated():
    context = build_context("Budget deficit narrows", TEXT, ML, EVIDENCE)
    sources = context["retrieved_sources"]
    assert sources[0]["source_type"] == "official"
    assert sources[0]["publisher"] == "Ministry of Finance"
    assert sources[0]["syndicated_copies"] == 1  # Dawn copy counted once
    assert [s["publisher"] for s in sources] == [
        "Ministry of Finance", "Geo News"]
    collection = context["source_collection"]
    assert collection["official_count"] == 1
    assert collection["independent_reports"] == 2
    assert "finance.gov.pk" in collection["different_websites"]


def test_dataset_agent_uses_real_shipped_record_only():
    record = dataset_and_model_record(ML, None)
    metrics = json.loads((ROOT / "models" / "metrics.json")
                         .read_text("utf-8"))
    assert record["articles_used"] == \
        metrics["dataset"]["articles_used"]
    assert record["selected_language"] == "English"
    assert "pattern" in record["note"]
    urdu = dataset_and_model_record(
        dict(ML, language={"code": "ur", "name": "Urdu",
                           "model_accuracy_percent": 86.3}), None)
    assert "Ax-to-Grind" in urdu["dataset_name"]
    assert urdu["articles_used"] == 8597


def test_one_final_answer_structure_no_agent_answers():
    report = {
        "status": "SUPPORTED",
        "explanation": "Official and trusted sources report the same "
                       "figures.",
        "claims": [{"claim": "Deficit narrowed", "status": "SUPPORTED",
                    "reason": "Reported officially and by Geo News.",
                    "supporting_sources": [
                        "https://finance.gov.pk/news/1",
                        "https://www.geo.tv/latest/456"],
                    "contradicting_sources": []}],
        "citations": ["https://finance.gov.pk/news/1",
                      "https://www.geo.tv/latest/456"],
        "limitations": [],
    }
    result = run_deep_check("Budget deficit narrows", TEXT, ML,
                            EVIDENCE, runner=_runner(report))
    answer = result["final_answer"]
    assert result["one_final_answer"] is True
    assert answer["generated_once"] is True
    assert answer["verdict"] == "SUPPORTED"
    assert answer["claims_table"][0]["status"] == "SUPPORTED"
    assert answer["sources_used"]["official"][0]["publisher"] == \
        "Ministry of Finance"
    assert answer["sources_used"]["official"][0]["source_type"] == \
        "official"
    assert answer["sources_used"]["trusted_news"][0]["domain"] == \
        "www.geo.tv"
    assert answer["model_scores"]["tfidf"]["leaning"] == "REAL"
    assert "not proof" in answer["model_scores"]["note"]
    assert len(answer["agents_worked_together"]) == 12
    # Per-agent working notes never reach the result.
    assert "SECRET AGENT ANSWER" not in json.dumps(result)
    assert len(result["agent_steps"]) == 12
    assert all(step["summary"].startswith("Completed:")
               for step in result["agent_steps"])


def test_missing_evidence_is_unverified_one_answer():
    report = {"status": "SUPPORTED", "explanation": "Trust me.",
              "claims": [], "citations": [], "limitations": []}
    result = run_deep_check(
        "Headline", TEXT, ML,
        {"state": "not_found", "official_matches": [],
         "trusted_matches": [], "factcheck_matches": []},
        runner=_runner(report))
    assert result["final_answer"]["verdict"] == "UNVERIFIED"
    assert result["final_answer"]["sources_used"] == {
        "official": [], "fact_checkers": [], "trusted_news": []}


def test_copied_reports_alone_cannot_support():
    # Official + copied Dawn version only = one independent report.
    evidence = dict(EVIDENCE)
    evidence["trusted_matches"] = EVIDENCE["trusted_matches"][:1]
    report = {
        "status": "SUPPORTED", "explanation": "Two websites say so.",
        "claims": [],
        "citations": ["https://finance.gov.pk/news/1",
                      "https://www.dawn.com/news/123"],
        "limitations": [],
    }
    result = run_deep_check("Budget deficit narrows", TEXT, ML,
                            evidence, runner=_runner(report))
    assert result["final_answer"]["verdict"] == "PARTLY SUPPORTED"
    assert "only one source" in result["explanation"].lower()


def test_evidence_search_collects_official_group():
    ev._cache.clear()

    def rss(items):
        body = "".join(
            "<item><title>{title}</title><link>{link}</link>"
            "<pubDate>Mon, 15 Dec 2026 10:00:00 GMT</pubDate>"
            "<description>{desc}</description>"
            "<source>{source}</source></item>".format(**item)
            for item in items)
        return (f'<?xml version="1.0"?><rss version="2.0"><channel>'
                f"{body}</channel></rss>").encode()

    headline = "State Bank keeps policy rate at 11 percent"
    body = ("The State Bank of Pakistan kept the policy rate at "
            "11 percent, the central bank announced on Monday.")
    official = {"title": "State Bank keeps policy rate at 11 percent",
                "link": "https://www.sbp.org.pk/press/1",
                "desc": "Policy rate kept at 11 percent.",
                "source": "State Bank of Pakistan"}
    dawn = {"title": "State Bank holds policy rate steady at 11pc",
            "link": "https://www.dawn.com/news/9",
            "desc": "State Bank kept policy rate at 11 percent.",
            "source": "Dawn"}

    def fetch(url):
        if "site%3Agov.pk" in url or "site:gov.pk" in url \
                or "sbp.org.pk" in url and "dawn" not in url:
            return rss([official])
        if "sochfactcheck" in url:
            return rss([])
        return rss([dawn])

    result = ev.search_evidence(headline, body, fetcher=fetch)
    assert result["official_matches"], result
    assert result["official_matches"][0]["source_type"] == "official"
    assert result["official_matches"][0]["publisher"] == \
        "State Bank of Pakistan"
    assert result["source_groups"]["official"] == 1
    assert result["independent_source_count"] >= 2
    ev._cache.clear()


def test_ui_renders_one_final_answer_only():
    js = (ROOT / "static" / "js" / "app.js").read_text("utf-8")
    html = (ROOT / "templates" / "index.html").read_text("utf-8")
    assert "renderDeepFinalAnswer" in js
    assert "data.final_answer" in js
    assert "agent_steps" not in js          # no per-agent answers
    assert "DEEP_AGENTS" not in js          # no fake waiting list
    assert js.count("deep-final-verdict") == 1
    assert "one final answer" in html.lower()
    assert "evidence-official" in html
    assert "Official sources" in js
    for banned in ("demo", "practice project", "prototype"):
        assert banned not in html.lower()
