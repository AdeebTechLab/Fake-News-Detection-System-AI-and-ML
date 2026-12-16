"""Deterministic Phase 1 content signals for English and Urdu news.

These signals sit *beside* the TF-IDF + Logistic Regression writing-style
model.  They never change the ML probability and they are not proof:
a sensational headline can still be true, and a calm headline can still
be false.  Their job is to make short/social inputs, misleading-headline
patterns and old-news-shared-as-breaking visible instead of hiding them
behind one Real/Fake number.

No source links are generated here, missing evidence is never treated
as fake, and nothing in this module promises 100% accuracy.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timezone

from .preprocessing import clean_text, clean_text_language

# ----------------------------------------------------------------------
# Publication-date parsing / old-news context
# ----------------------------------------------------------------------
_DATE_FORMATS = (
    "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S.%f%z",
    "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y",
    "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y",
    "%d %B %Y %H:%M", "%B %d, %Y %H:%M",
    "%a, %d %b %Y %H:%M:%S %z", "%a, %d %b %Y %H:%M:%S",
    "%Y%m%d",
)

_BREAKING_RE = re.compile(
    r"\b(breaking(?:\s+news)?|just\s+in|urgent|live\s+updates?|"
    r"developing\s+story|happening\s+now)\b", re.I)
_BREAKING_URDU = ("بریکنگ", "تازہ ترین", "ابھی ابھی", "اہم خبر")


def parse_publication_date(value: object) -> date | None:
    """Parse a publisher-supplied date string; None when unusable.

    Accepts ISO/RFC strings, common English date formats, a bare
    ``YYYYMMDD`` (YouTube ``upload_date``) and epoch seconds.
    Never guesses: an unparseable value returns None.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)) and value > 0:
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc).date()
        except (OverflowError, OSError, ValueError):
            return None
    text = str(value).strip()
    if not text:
        return None
    normalised = text.replace("Z", "+0000")
    normalised = re.sub(r"([+-]\d{2}):(\d{2})$", r"\1\2", normalised)
    # Drop a trailing timezone name such as PKT/GMT that strptime
    # cannot read portably; the calendar date is what matters here.
    normalised = re.sub(r"\s+(PKT|GMT|UTC|BST|IST)$", "", normalised, flags=re.I)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(normalised, fmt).date()
        except ValueError:
            continue
    match = re.search(r"(20\d{2})-(\d{2})-(\d{2})", text)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)),
                        int(match.group(3)))
        except ValueError:
            return None
    return None


def has_breaking_language(headline: str, text: str = "") -> bool:
    combined = f"{headline or ''} {text or ''}"
    if _BREAKING_RE.search(combined):
        return True
    return any(phrase in combined for phrase in _BREAKING_URDU)


def date_context(published: object, headline: str = "", text: str = "",
                 *, today: date | None = None) -> dict:
    """Age + old-news-as-breaking context for a publication date."""
    parsed = published if isinstance(published, date) else \
        parse_publication_date(published)
    if parsed is None:
        return {
            "published_at": None, "age_days": None,
            "is_old": False, "breaking_language": has_breaking_language(
                headline, text),
            "old_news_warning": None,
        }
    today = today or datetime.now(timezone.utc).date()
    age_days = (today - parsed).days
    breaking = has_breaking_language(headline, text)
    warning = None
    if age_days < 0:
        warning = (
            f"The page gives a future publication date "
            f"({parsed.isoformat()}). Check the original source and date "
            "before sharing."
        )
    elif age_days >= 30 and breaking:
        warning = (
            f"Old news shared as breaking: this was published on "
            f"{parsed.isoformat()} ({age_days} days ago), but the wording "
            "presents it as new. Check the original date before sharing."
        )
    elif age_days >= 365:
        warning = (
            f"This story was published on {parsed.isoformat()} "
            f"({age_days} days ago). Old reports can be reshared out of "
            "context, so check whether anything has changed since."
        )
    return {
        "published_at": parsed.isoformat(),
        "age_days": age_days,
        "is_old": age_days >= 30,
        "breaking_language": breaking,
        "old_news_warning": warning,
    }


# ----------------------------------------------------------------------
# Input kind: headline-only / short / social / transcript / full article
# ----------------------------------------------------------------------
def input_kind(headline: str, body: str, content_type: str = "article") -> dict:
    headline_words = len((headline or "").split())
    body_words = len((body or "").split())
    total = headline_words + body_words
    if content_type == "x_post":
        kind, label = "social_post", "Social-media post"
    elif content_type.startswith("youtube"):
        kind, label = "video_transcript", "Video transcript/description"
    elif body_words == 0 and headline_words:
        kind, label = "headline_only", "Headline only"
    elif total < 40:
        kind, label = "short_text", "Short text"
    elif total < 120:
        kind, label = "short_article", "Short article"
    else:
        kind, label = "full_article", "Full article"
    return {
        "input_kind": kind,
        "input_kind_label": label,
        "headline_word_count": headline_words,
        "body_word_count": body_words,
        "total_word_count": total,
        "is_short": kind in {"headline_only", "short_text", "social_post"},
    }


# ----------------------------------------------------------------------
# Misleading-headline signals (deterministic, probability unchanged)
# ----------------------------------------------------------------------
_SENSATIONAL_EN = (
    "shocking", "secret", "exposed", "miracle", "you won't believe",
    "you will not believe", "they don't want you to know",
    "wake up", "share before", "before they delete", "terrified",
    "bombshell", "mind-blowing", "unbelievable", "hidden truth",
    "cover-up", "cover up", "scandal", "outrageous", "insane",
)
_SENSATIONAL_URDU = (
    "حیران کن", "خفیہ", "راز", "معجزہ", "دھماکہ خیز", "سنسی خیز",
    "یقین نہیں آئے گا", "شیئر کریں", "حقیقت سامنے آ گئی",
)
_ABSOLUTE_RE = re.compile(
    r"\b(always|never|everyone|nobody|no one|all of them|100%|"
    r"guaranteed|proven cure|cures every)\b", re.I)
_VAGUE_RE = re.compile(
    r"\b(sources say|insiders say|reports claim|it is being said|"
    r"some people say|they say)\b", re.I)
_VAGUE_URDU = ("ذرائع کے مطابق", "کہا جا رہا ہے", "اطلاعات ہیں")


def _content_terms(text: str, language_code: str) -> set[str]:
    if language_code == "en":
        return set(clean_text(text).split())
    return set(clean_text_language(text, language_code).split())


def headline_signals(headline: str, body: str,
                     language_code: str = "en") -> list[dict]:
    """Plain-language misleading-headline signals.

    Labels are always English letters, including for Urdu input, and
    no headline words are echoed back — only the pattern found.
    """
    head = (headline or "").strip()
    if not head:
        return []
    signals: list[dict] = []

    def add(code: str, label: str, detail: str, severity: str = "medium"):
        signals.append({"code": code, "label": label,
                        "detail": detail, "severity": severity})

    lowered = head.lower()
    sensational = [p for p in _SENSATIONAL_EN if p in lowered]
    sensational += [p for p in _SENSATIONAL_URDU if p in head]
    if sensational:
        add("sensational_language", "Sensational headline language",
            "Words such as shocking/secret/miracle-style phrasing are "
            "used to push emotion. That does not prove the story false, "
            "but read the evidence before sharing.",
            "high" if len(sensational) >= 2 else "medium")

    letters = [c for c in head if c.isalpha() and c.isascii()]
    if len(letters) >= 12:
        upper_ratio = sum(c.isupper() for c in letters) / len(letters)
        if upper_ratio >= 0.6:
            add("excessive_capitals", "Headline mostly in capital letters",
                "Heavy capitalisation is common in viral posts and is "
                "rare in established news headlines.")
    if head.count("!") >= 2:
        add("excessive_exclamation", "Repeated exclamation marks",
            "Two or more exclamation marks in a headline is a "
            "clickbait-style pattern.")
    if head.rstrip().endswith("?"):
        add("question_headline", "Question headline",
            "A headline written as a question often implies a claim "
            "the article itself does not prove.")
    if _ABSOLUTE_RE.search(head):
        add("absolute_claim", "Absolute claim in headline",
            "Words such as always/never/everyone/100% leave no room "
            "for exceptions. Real reporting is usually more careful.")
    if _VAGUE_RE.search(head) or any(p in head for p in _VAGUE_URDU):
        add("vague_attribution", "Vague source in headline",
            "The headline leans on unnamed sources. Look for a named "
            "person, organisation or document in the article.")

    # Headline/body mismatch: only when both sides have enough content
    # words for the comparison to mean anything.
    if body and len(body.split()) >= 25:
        head_terms = _content_terms(head, language_code)
        body_terms = _content_terms(body, language_code)
        if len(head_terms) >= 4 and body_terms:
            overlap = len(head_terms & body_terms) / len(head_terms)
            if overlap < 0.25:
                add("headline_body_mismatch",
                    "Headline words barely appear in the article",
                    "Less than a quarter of the headline's key words "
                    "appear in the text, which can mean a misleading or "
                    "mismatched headline.",
                    "high")
    return signals


def analyse_content(headline: str, body: str, language_code: str = "en",
                    content_type: str = "article") -> dict:
    """Combined Phase 1 content analysis for one check."""
    kind = input_kind(headline, body, content_type)
    signals = headline_signals(headline, body, language_code)
    return {
        **kind,
        "headline_signals": signals,
        "headline_signal_count": len(signals),
        "note": (
            "Headline signals are deterministic writing patterns shown "
            "beside the model result. They do not change the ML "
            "probability and do not prove a story true or false."
        ),
    }
