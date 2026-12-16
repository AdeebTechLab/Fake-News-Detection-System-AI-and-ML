"""Phase 1 English/Urdu improvement tests (offline, deterministic)."""

import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import create_app  # noqa: E402
from src.content_signals import (  # noqa: E402
    analyse_content, date_context, headline_signals, input_kind,
    parse_publication_date)
from src.evaluate_real_world import run_cases  # noqa: E402
from src.link_extractor import parse_article_metadata  # noqa: E402

URDU_HEADLINE = "حکومت کا تعلیم اور صحت کے لیے نئے بجٹ کا اعلان"
URDU_BODY = (
    "حکومت نے اعلان کیا ہے کہ نئے بجٹ میں تعلیم اور صحت کے لیے مزید رقم "
    "مختص کی جائے گی۔ وزیر خزانہ نے قومی اسمبلی میں خطاب کرتے ہوئے کہا کہ "
    "عوام کو ریلیف دینا حکومت کی اولین ترجیح ہے اور مہنگائی پر قابو پانے "
    "کے لیے اقدامات کیے جا رہے ہیں۔ حکام کے مطابق نئے منصوبوں پر کام "
    "اگلے ماہ سے شروع ہو جائے گا۔"
)


def client():
    app = create_app(evidence=False)
    app.config["TESTING"] = True
    return app.test_client()


def test_parse_publication_date_formats():
    assert parse_publication_date("2026-12-15T08:30:00+05:00") == date(2026, 12, 15)
    assert parse_publication_date("2026-12-15") == date(2026, 12, 15)
    assert parse_publication_date("15 December 2026") == date(2026, 12, 15)
    assert parse_publication_date("December 15, 2026") == date(2026, 12, 15)
    assert parse_publication_date("20261215") == date(2026, 12, 15)
    assert parse_publication_date("Tue, 15 Dec 2026 03:00:00 GMT") == date(2026, 12, 15)
    assert parse_publication_date("not a date") is None
    assert parse_publication_date("") is None
    assert parse_publication_date(None) is None


def test_old_news_as_breaking_warning():
    old = date_context("2024-01-15", "BREAKING: Assembly session begins",
                       today=date(2026, 12, 15))
    assert old["is_old"] is True
    assert old["breaking_language"] is True
    assert "Old news shared as breaking" in old["old_news_warning"]
    fresh = date_context("2026-12-15", "BREAKING: Assembly session begins",
                         today=date(2026, 12, 15))
    assert fresh["age_days"] == 0
    assert fresh["old_news_warning"] is None
    urdu = date_context("2024-01-15", "بریکنگ نیوز: اجلاس شروع",
                        today=date(2026, 12, 15))
    assert urdu["breaking_language"] is True
    assert urdu["old_news_warning"]
    unknown = date_context("", "BREAKING news")
    assert unknown["published_at"] is None
    assert unknown["old_news_warning"] is None


def test_article_metadata_extraction():
    page = """
    <html><head>
      <meta property="og:site_name" content="Dawn">
      <meta property="article:published_time" content="2026-12-15T08:30:00+05:00">
      <meta property="article:modified_time" content="2026-12-15T10:00:00+05:00">
      <meta name="author" content="Staff Reporter">
      <script type="application/ld+json">
      {"@type":"NewsArticle","publisher":{"@type":"Organization","name":"Ignored Publisher"},
       "datePublished":"2026-12-14"}
      </script>
    </head><body><p>Body.</p></body></html>
    """
    meta = parse_article_metadata(page, "https://www.dawn.com/news/1")
    assert meta["publisher"] == "Dawn"
    assert meta["author"] == "Staff Reporter"
    assert meta["published_at"] == "2026-12-15"
    assert meta["modified_at"] == "2026-12-15"


def test_article_metadata_json_ld_and_host_fallback():
    page = """
    <html><head><script type="application/ld+json">
    {"@graph":[{"@type":"NewsArticle",
      "publisher":{"name":"Geo News"},
      "author":[{"name":"Web Desk"}],
      "datePublished":"2026-12-10T09:00:00Z"}]}
    </script></head><body></body></html>
    """
    meta = parse_article_metadata(page, "https://www.geo.tv/latest/1")
    assert meta["publisher"] == "Geo News"
    assert meta["author"] == "Web Desk"
    assert meta["published_at"] == "2026-12-10"
    bare = parse_article_metadata("<html></html>", "https://example.com/x")
    assert bare["publisher"] == "example.com"
    assert bare["published_at"] == ""


def test_input_kind_classification():
    assert input_kind("Only a headline here", "")["input_kind"] == "headline_only"
    assert input_kind("", "short post text here")["input_kind"] == "short_text"
    assert input_kind("", "word " * 30, "x_post")["input_kind"] == "social_post"
    assert input_kind("Head", "word " * 200)["input_kind"] == "full_article"
    assert input_kind("Head", "word " * 60)["input_kind"] == "short_article"


def test_headline_signals_english():
    signals = headline_signals(
        "SHOCKING secret exposed: everyone must see this!!!",
        "The city council voted on Monday to approve the annual budget "
        "after a long debate. Officials said the budget includes funding "
        "for schools, roads and hospitals across the district this year.",
        "en")
    codes = {s["code"] for s in signals}
    assert "sensational_language" in codes
    assert "absolute_claim" in codes
    assert "excessive_exclamation" in codes
    assert "headline_body_mismatch" in codes
    calm = headline_signals(
        "Senate approves infrastructure bill after negotiation",
        "The Senate voted to approve the infrastructure bill after "
        "negotiation between party leaders, officials said on Thursday. "
        "The bill funds roads, bridges and public transit projects.",
        "en")
    assert calm == []


def test_headline_signals_urdu_labels_english_only():
    signals = headline_signals("حیران کن خفیہ راز سامنے آ گیا!!!",
                               URDU_BODY, "ur")
    assert signals
    assert signals[0]["code"] == "sensational_language"
    for signal in signals:
        assert signal["label"].isascii()
        assert signal["detail"].isascii()


def test_predict_includes_content_analysis_and_caps_short_reliability():
    response = client().post(
        "/api/predict",
        json={"headline": "Government announces new budget for education"})
    assert response.status_code == 200
    data = response.get_json()
    analysis = data["content_analysis"]
    assert analysis["input_kind"] == "headline_only"
    assert analysis["is_short"] is True
    assert data["reliability"] == "Low"
    assert any("Headline only" in w for w in data["warnings"])


def test_predict_urdu_content_analysis():
    response = client().post(
        "/api/predict", json={"headline": URDU_HEADLINE, "text": URDU_BODY})
    assert response.status_code == 200
    data = response.get_json()
    assert data["language"]["code"] == "ur"
    assert data["content_analysis"]["input_kind"] == "short_article"
    assert data["content_analysis"]["headline_signal_count"] == 0


def test_real_world_cases_file_and_record():
    base = Path(__file__).resolve().parent.parent
    document = json.loads(
        (base / "data" / "real_world_cases.json").read_text(encoding="utf-8"))
    cases = document["cases"]
    assert {c["language"] for c in cases} == {"en", "ur"}
    categories = {c["category"] for c in cases}
    assert {"genuine_style_article", "verified_false_style_article",
            "short_headline", "misleading_headline",
            "old_news_as_breaking"} <= categories
    rows = run_cases(cases, today=date(2026, 12, 15))
    by_id = {r["case_id"]: r for r in rows}
    assert by_id["en-real-style-article"]["correct"] is True
    assert by_id["ur-real-style-article"]["correct"] is True
    assert by_id["en-old-as-breaking"]["old_news_warning"] is True
    assert by_id["en-misleading-headline"]["headline_signal_count"] >= 2
    assert by_id["ur-short-headline"]["input_type"] == "headline_only"
    for row in rows:
        assert row["evidence_state"] == "not_searched"
        assert row["evidence_sources"] == ""


def test_analyse_content_note_honesty():
    analysis = analyse_content("A calm headline", "word " * 50, "en")
    assert "do not change the ML probability" in analysis["note"]
    assert "100%" not in analysis["note"]
