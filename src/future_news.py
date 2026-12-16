"""Frozen future-news test set: scaffold, validation, evaluation.

The point of this set is honesty about *new* news: cases are
collected after the freeze date, labelled from the publisher or a
fact-checker, and never trained on.  If a case is ever used for
training it must be removed from this file first, and results quoted
from earlier runs stop being "unseen" results.

No cases are invented here.  ``data/future_news_test.json`` ships with
an empty case list plus a clearly-marked template; accuracy stays
``null`` until real sourced cases are added.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import date
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CASES_PATH = BASE_DIR / "data" / "future_news_test.json"
REPORT_CSV = BASE_DIR / "reports" / "future_news_record.csv"
REPORT_JSON = BASE_DIR / "reports" / "future_news_record.json"
FREEZE_DATE = date(2026, 12, 15)

REQUIRED_FIELDS = (
    "id", "language", "category", "headline", "text", "source_url",
    "publisher", "published_at", "collected_at", "expected_verdict",
    "label_source",
)
LANGUAGES = {"en", "ur", "pa"}
CATEGORIES = {
    "genuine_current_news", "verified_false_claim", "misleading_headline",
    "old_news_as_new", "partly_true_claim", "conflicting_evidence",
    "short_social_post", "youtube_transcript",
}


def _parse_date(value, field, case_id, errors):
    try:
        return date.fromisoformat(str(value))
    except (TypeError, ValueError):
        errors.append(f"{case_id}: {field} must be an ISO date (YYYY-MM-DD)")
        return None


def validate_cases(document: dict) -> list[str]:
    """Return validation errors; an empty list means the set is usable."""
    errors: list[str] = []
    if not isinstance(document, dict):
        return ["document must be a JSON object"]
    cases = document.get("cases")
    if not isinstance(cases, list):
        return ["'cases' must be a list"]
    seen_ids: set[str] = set()
    for position, case in enumerate(cases):
        case_id = str(case.get("id") or f"case-{position + 1}") \
            if isinstance(case, dict) else f"case-{position + 1}"
        if not isinstance(case, dict):
            errors.append(f"{case_id}: case must be an object")
            continue
        for field in REQUIRED_FIELDS:
            if not str(case.get(field) or "").strip():
                errors.append(f"{case_id}: missing required field '{field}'")
        if case_id in seen_ids:
            errors.append(f"{case_id}: duplicate id")
        seen_ids.add(case_id)
        if case.get("language") not in LANGUAGES:
            errors.append(f"{case_id}: language must be one of en/ur/pa")
        if case.get("category") not in CATEGORIES:
            errors.append(
                f"{case_id}: category must be one of {sorted(CATEGORIES)}")
        if str(case.get("expected_verdict", "")).upper() not in {
                "REAL", "FAKE"}:
            errors.append(
                f"{case_id}: expected_verdict must be REAL or FAKE "
                "(take it from the publisher/fact-checker, never guess)")
        url = str(case.get("source_url") or "")
        if url and not url.startswith(("https://", "http://")):
            errors.append(f"{case_id}: source_url must be a real http(s) link")
        published = _parse_date(case.get("published_at"), "published_at",
                                case_id, errors)
        collected = _parse_date(case.get("collected_at"), "collected_at",
                                case_id, errors)
        if published and published <= FREEZE_DATE:
            errors.append(
                f"{case_id}: published_at must be after the freeze date "
                f"{FREEZE_DATE.isoformat()} (this set tests future news)")
        if published and collected and collected < published:
            errors.append(f"{case_id}: collected_at is before published_at")
        if case.get("used_for_training"):
            errors.append(
                f"{case_id}: used_for_training is true — a trained-on case "
                "is no longer an unseen test case; remove it")
    return errors


def evaluate_cases(cases: list[dict], predictor) -> dict:
    rows = []
    for case in cases:
        result = predictor.predict(case.get("headline", ""),
                                   case.get("text", ""))
        expected = str(case["expected_verdict"]).upper()
        rows.append({
            "case_id": case["id"],
            "language": case["language"],
            "detected_language": result["language"]["code"],
            "category": case["category"],
            "publisher": case["publisher"],
            "published_at": case["published_at"],
            "expected_verdict": expected,
            "prediction": result["prediction"],
            "verdict": result["verdict"],
            "confidence_percent": result["confidence_percent"],
            "correct": result["prediction"] == expected,
            "source_url": case["source_url"],
            "label_source": case["label_source"],
        })
    correct = sum(row["correct"] for row in rows)
    by_language = {}
    for language in sorted({row["language"] for row in rows}):
        subset = [row for row in rows if row["language"] == language]
        by_language[language] = {
            "cases": len(subset),
            "correct": sum(row["correct"] for row in subset),
            "accuracy": round(
                sum(row["correct"] for row in subset) / len(subset), 4),
        }
    return {
        "freeze_date": FREEZE_DATE.isoformat(),
        "cases": len(rows),
        "correct": correct,
        "accuracy": round(correct / len(rows), 4) if rows else None,
        "by_language": by_language,
        "by_category": dict(Counter(row["category"] for row in rows)),
        "note": ("Frozen future-news set: cases collected after the freeze "
                 "date and never trained on. Accuracy is null until real "
                 "sourced cases are added; small sets prove little."),
        "rows": rows,
    }


def main() -> None:
    document = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    errors = validate_cases(document)
    if errors:
        print("Future-news set is NOT valid:")
        for error in errors:
            print(f"  - {error}")
        raise SystemExit(1)
    from .predictor import NewsPredictor
    summary = evaluate_cases(document.get("cases", []), NewsPredictor())
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fields = ["case_id", "language", "detected_language", "category",
              "publisher", "published_at", "expected_verdict", "prediction",
              "verdict", "confidence_percent", "correct", "source_url",
              "label_source"]
    with REPORT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary["rows"])
    REPORT_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Frozen future-news cases: {summary['cases']} "
          f"(freeze date {summary['freeze_date']})")
    print("Accuracy: " + ("not available yet — add real sourced cases"
                          if summary["accuracy"] is None else
                          f"{summary['correct']}/{summary['cases']} "
                          f"= {summary['accuracy']:.1%}"))
    print(f"Wrote {REPORT_CSV} and {REPORT_JSON}")


if __name__ == "__main__":
    main()
