"""Verdict-first UI: REAL NEWS / FAKE NEWS / UNCERTAIN — VERIFY is
the first, largest thing in Fast Check and combined results.

Evidence decides where it exists; missing evidence is never fake;
a confident ML-only result is labelled as writing-style only.
Long vertical reading flow with wide horizontal sections inside.
"""
import json
import re
from pathlib import Path

from src.combined import build_combined
from src.overall import build_overall, display_verdict_for

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
JS = (ROOT / "static" / "js" / "app.js").read_text(encoding="utf-8")
CSS = (ROOT / "static" / "css" / "style.css").read_text(encoding="utf-8")
REMOVED_SCRIPT = re.compile("[\\u0900-\\u097f\\ua8e0-\\ua8ff\\u0a00-\\u0a7f]")

UNCERTAIN_ML = {"leaning": "FAKE", "reliability": "Low",
                "verdict_status": "uncertain",
                "probabilities": {"real": 0.079, "fake": 0.921}}


def test_supported_evidence_is_real_news_first():
    overall = build_overall(UNCERTAIN_ML, {
        "state": "supported", "independent_source_count": 6})
    display = overall["display_verdict"]
    assert display["word"] == "REAL NEWS"
    assert display["kind"] == "real"
    assert display["real_percent"] == 7.9
    assert display["fake_percent"] == 92.1
    assert "Evidence first" in display["basis"]


def test_debunked_evidence_is_fake_news_first():
    overall = build_overall(UNCERTAIN_ML, {
        "state": "fact_check_found",
        "factcheck_matches": [{"debunks_claim": True}]})
    assert overall["display_verdict"]["word"] == "FAKE NEWS"
    assert overall["display_verdict"]["kind"] == "fake"


def test_one_source_mixed_missing_are_uncertain_never_fake():
    for evidence in [
            {"state": "supported", "independent_source_count": 1},
            {"state": "one_trusted"},
            {"state": "mixed"},
            {"state": "not_found"},
            {"state": "unavailable"},
            {"state": "fact_check_found",
             "factcheck_matches": [{"debunks_claim": False}]}]:
        display = build_overall(UNCERTAIN_ML, evidence)["display_verdict"]
        assert display["word"] == "UNCERTAIN — VERIFY", evidence
        assert display["kind"] == "uncertain"


def test_ml_only_confident_labelled_style_only():
    result = dict(UNCERTAIN_ML, verdict_status="confident")
    display = build_overall(result, None)["display_verdict"]
    assert display["word"] == "FAKE NEWS"
    assert display["basis"] == (
        "ML writing-style result — evidence not confirmed")
    result = dict(result, leaning="REAL")
    assert build_overall(result, None)["display_verdict"]["word"] \
        == "REAL NEWS"


def test_ml_only_short_or_low_confidence_is_uncertain():
    # verdict_status uncertain covers short input and below-65%.
    display = build_overall(UNCERTAIN_ML, None)["display_verdict"]
    assert display["word"] == "UNCERTAIN — VERIFY"
    assert "evidence not confirmed" in display["basis"]


def test_final_answer_status_decides_combined_word():
    overall = build_overall(UNCERTAIN_ML, {"state": "not_found"})
    for status, word in [("SUPPORTED", "REAL NEWS"),
                         ("CONTRADICTED", "FAKE NEWS"),
                         ("PARTLY SUPPORTED", "UNCERTAIN — VERIFY"),
                         ("MIXED EVIDENCE", "UNCERTAIN — VERIFY"),
                         ("UNVERIFIED", "UNCERTAIN — VERIFY")]:
        display = display_verdict_for(
            overall, UNCERTAIN_ML, final_answer={"verdict": status})
        assert display["word"] == word, status


def test_combined_carries_display_verdict_first_class():
    combined = build_combined(
        ml_result={**UNCERTAIN_ML, "verdict": "Uncertain — verify",
                   "language": {"name": "English", "code": "en"}},
        evidence={"state": "supported", "independent_source_count": 3,
                  "headline": "Supported", "official_matches": [],
                  "factcheck_matches": [], "trusted_matches": []},
        claims={"overall_status": "SUPPORTED", "claims": []},
        transformer=None,
        crewai={"status": "blocked", "agents": [{}] * 9,
                "message": "blocked"},
        final_answer={"verdict": "SUPPORTED", "generated_once": True},
        overall=build_overall(UNCERTAIN_ML, {
            "state": "supported", "independent_source_count": 3}))
    assert combined["display_verdict"]["word"] == "REAL NEWS"
    assert combined["steps"][-1]["detail"] == "REAL NEWS"
    assert not REMOVED_SCRIPT.search(json.dumps(combined))


def test_fast_result_big_verdict_is_first_then_bars_evidence_ml():
    order = [HTML.index(marker) for marker in [
        'id="big-verdict"', 'id="big-verdict-basis"',
        'id="big-value-real"', 'id="overall-headline"',
        'class="result-nav"', 'class="probability-block"',
        'id="evidence-box"', 'id="claims-box"', 'id="ml-detail"',
        'id="deep-box"', 'id="words-section"', 'id="feedback-box"']]
    assert order == sorted(order)
    for word in ["REAL NEWS", "FAKE NEWS", "UNCERTAIN — VERIFY"]:
        assert word in HTML or word in JS
    assert "ML writing-style result — evidence not confirmed" in HTML


def test_copy_and_screen_reader_lead_with_big_verdict():
    assert "SignalLens result: ${screenSafe(display.word)}" in JS
    copy_block = JS[JS.index("Copy summary"):]
    assert copy_block.index("SignalLens result:") < copy_block.index(
        "ML writing-style detail:")
    live = JS[JS.index('byId("result-live")'):]
    assert live.index("display.word") < live.index("ML writing-style")


def test_combined_panel_renders_verdict_before_steps_and_cards():
    panel = JS[JS.index("function renderCombinedPanel"):]
    assert panel.index("verdictFirst") < panel.index("combined-steps")
    assert panel.index("panel.appendChild(verdictFirst)") < \
        panel.index("panel.appendChild(steps)")
    assert panel.index("panel.appendChild(grid)") > \
        panel.index("panel.appendChild(steps)")
    # Combined output is the first child of its box in the page.
    box = HTML[HTML.index('id="combined-box"'):]
    assert box.index('id="combined-output"') < \
        box.index("ML + CrewAI together</h4>")


def test_long_vertical_wide_horizontal_layout():
    # One vertical column for the checker/result flow.
    assert ".checker-grid { grid-template-columns: minmax(0, 1fr)" in CSS
    # Wide horizontal strips inside sections on desktop.
    assert "grid-template-columns: repeat(4, minmax(0, 1fr))" in CSS
    assert "grid-template-columns: repeat(5, minmax(0, 1fr))" in CSS
    assert ".big-verdict {" in CSS and "clamp(3rem, 8vw, 5.2rem)" in CSS
    # Sticky mini verdict + section nav.
    assert 'id="sticky-verdict"' in HTML
    assert "watchStickyVerdict" in JS
    assert 'class="result-nav"' in HTML
    # Mobile stacks the strips vertically.
    mobile = CSS[CSS.index("@media (max-width: 680px)"):]
    assert ".combined-grid, .combined-steps" in mobile
    assert "grid-template-columns: minmax(0, 1fr)" in mobile
