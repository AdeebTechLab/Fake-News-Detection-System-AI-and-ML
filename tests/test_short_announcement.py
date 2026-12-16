"""Regression: short supported announcement must not headline Fake.

Exact user case (2026-12-16): a 58-word CM Punjab E-Bike Scheme
summary scored ~92% fake-style (Real 7.9% in the workspace model;
the user saw 2% Real on his PC) while live evidence found matching
trusted reports.  The ML probability must stay honest and unchanged;
the presented verdict becomes Uncertain (short, low reliability)
and the overall headline leads with the evidence.
"""
from pathlib import Path

from src.overall import build_overall
from src.predictor import NewsPredictor

E_BIKE = (
    "The CM Punjab E-Bike Scheme Phase 2 (under Chief Minister Maryam "
    "Nawaz Sharif's Green Initiative) is a subsidized financing "
    "program allocating 100,000 electric bikes and scooties with a "
    "PKR 90,000 government subsidy, 0% interest, no down payment, "
    "and roughly Rs. 3,000/month over 36 months—check your ballot "
    "status or apply updates on the CM Punjab E-Bike Scheme 2026 "
    "Overview."
)

SUPPORTED = {
    "state": "supported",
    "headline": "Supported by trusted outlets",
    "summary": "Matching reports were found.",
    "independent_source_count": 6,
    "official_matches": [], "trusted_matches": [{}] * 6,
    "factcheck_matches": [],
}


def test_ebike_short_announcement_is_uncertain_not_fake_headline():
    result = NewsPredictor().predict("", E_BIKE)
    # Honest raw score: the style model really does lean fake here.
    assert result["probabilities"]["real"] < 0.15
    assert result["leaning"] == "FAKE"
    # But a short low-reliability input gets no confident headline.
    assert result["verdict"] == "Uncertain — verify"
    assert result["verdict_status"] == "uncertain"
    assert result["verdict_reason"] == "short_input"
    assert result["reliability"] == "Low"
    assert result["risk_level"] == "Uncertain — verify"
    assert any("Short text" in w for w in result["warnings"])


def test_api_overall_leads_with_supported_evidence(monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "search_evidence",
                        lambda *a, **k: dict(SUPPORTED))
    client = app_module.create_app().test_client()
    data = client.post("/api/predict", json={"text": E_BIKE}).get_json()
    assert data["overall"]["status"] == "supported"
    assert data["overall"]["headline"] == "Evidence supports this claim"
    assert "disagreed" in data["overall"]["detail"]
    assert "not a guarantee" in data["overall"]["detail"]
    # ML probability untouched by the presentation layer.
    assert data["probabilities"]["real"] < 0.15
    assert data["verdict"] == "Uncertain — verify"


def test_overall_states_never_call_missing_evidence_fake():
    result = {"leaning": "FAKE", "reliability": "Low"}
    for evidence, status in [
            ({"state": "not_found"}, "unverified"),
            ({"state": "unavailable"}, "unverified"),
            ({"state": "mixed"}, "mixed"),
            ({"state": "supported", "independent_source_count": 1},
             "partly_supported"),
            (None, "style_only")]:
        overall = build_overall(result, evidence)
        assert overall["status"] == status
        assert "fake" not in overall["headline"].lower()
    debunk = build_overall(result, {
        "state": "fact_check_found",
        "factcheck_matches": [{"debunks_claim": True}]})
    assert debunk["status"] == "contradicted"


def test_full_article_keeps_confident_verdict():
    text = ("The finance minister told parliament on Monday that the "
            "budget deficit narrowed during the last quarter, according "
            "to official figures released by the statistics bureau. "
            "Lawmakers debated the report for several hours, while "
            "economists said revenue collection had improved across "
            "major sectors. The minister said further measures would "
            "be announced next month after consultation with provincial "
            "governments and business groups in the capital city. "
            "Opposition members asked for a detailed breakdown of "
            "spending and said they would study the figures before the "
            "next session of the assembly begins later this week.")
    result = NewsPredictor().predict("", text)
    assert result["statistics"]["word_count"] >= 60
    assert result["verdict_reason"] != "short_input"


def test_ui_has_one_overall_banner_above_style_verdict():
    root = Path(__file__).resolve().parent.parent
    html = (root / "templates" / "index.html").read_text(encoding="utf-8")
    js = (root / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert html.count('id="overall-box"') == 1
    assert html.index('id="overall-box"') < html.index('id="verdict"')
    assert "Result — evidence first" in html
    assert 'id="big-verdict"' in html
    assert html.index('id="big-verdict"') < html.index('id="verdict"')
    assert "style score" in html
    assert 'result.overall' in js
