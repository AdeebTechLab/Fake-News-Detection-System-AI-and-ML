"""Run the Phase 1 English/Urdu real-world test record.

Usage:
    python -m src.evaluate_real_world

Reads ``data/real_world_cases.json`` and writes
``reports/real_world_test_record.csv`` + ``.json`` with, per case:
input language/type, expected verdict, SignalLens prediction,
confidence, evidence sources, and whether the result was correct.

Evidence search is NOT run here (offline, reproducible); the record
says ``not_searched`` honestly instead of inventing sources.  Cases
with ``expected_verdict: ANY`` test signals/handling only and are
excluded from the accuracy count.  No result here promises 100%.
"""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

from .content_signals import date_context
from .predictor import NewsPredictor

BASE_DIR = Path(__file__).resolve().parent.parent
CASES_PATH = BASE_DIR / "data" / "real_world_cases.json"
REPORT_CSV = BASE_DIR / "reports" / "real_world_test_record.csv"
REPORT_JSON = BASE_DIR / "reports" / "real_world_test_record.json"

FIELDS = [
    "case_id", "language", "category", "input_type", "expected_verdict",
    "prediction", "verdict", "confidence_percent", "reliability",
    "headline_signal_count", "headline_signals", "published_at",
    "age_days", "old_news_warning", "evidence_state", "evidence_sources",
    "source_url", "correct",
]


def run_cases(cases: list[dict], predictor: NewsPredictor | None = None,
              *, today: date | None = None) -> list[dict]:
    predictor = predictor or NewsPredictor()
    rows = []
    for case in cases:
        headline = case.get("headline", "")
        text = case.get("text", "")
        result = predictor.predict(headline, text)
        analysis = result.get("content_analysis") or {}
        dates = date_context(case.get("published_at"), headline, text,
                             today=today)
        expected = str(case.get("expected_verdict", "ANY")).upper()
        correct = "" if expected == "ANY" else (
            result["prediction"] == expected)
        rows.append({
            "case_id": case.get("id", ""),
            "language": result["language"]["code"],
            "category": case.get("category", ""),
            "input_type": analysis.get("input_kind", ""),
            "expected_verdict": expected,
            "prediction": result["prediction"],
            "verdict": result["verdict"],
            "confidence_percent": result["confidence_percent"],
            "reliability": result["reliability"],
            "headline_signal_count": analysis.get(
                "headline_signal_count", 0),
            "headline_signals": ";".join(
                s["code"] for s in analysis.get("headline_signals", [])),
            "published_at": dates["published_at"] or "",
            "age_days": dates["age_days"] if dates["age_days"] is not None
            else "",
            "old_news_warning": bool(dates["old_news_warning"]),
            "evidence_state": "not_searched",
            "evidence_sources": "",
            "source_url": case.get("source_url", ""),
            "correct": correct,
        })
    return rows


def main() -> None:
    document = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    rows = run_cases(document.get("cases", []))
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    scored = [r for r in rows if r["correct"] != ""]
    correct = sum(1 for r in scored if r["correct"])
    summary = {
        "cases": len(rows),
        "scored_cases": len(scored),
        "correct": correct,
        "accuracy_on_scored_cases": (
            round(correct / len(scored), 4) if scored else None),
        "note": ("Starter style/signal cases only; add real sourced "
                 "cases before quoting this as real-world accuracy. "
                 "Evidence was not searched in this offline run."),
        "rows": rows,
    }
    REPORT_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8")
    for row in rows:
        print(f"{row['case_id']}: {row['language']} "
              f"{row['input_type']} -> {row['verdict']} "
              f"({row['confidence_percent']}%) "
              f"signals={row['headline_signal_count']} "
              f"correct={row['correct']}")
    print(f"Wrote {REPORT_CSV} and {REPORT_JSON}")
    if scored:
        print(f"Scored cases: {correct}/{len(scored)} correct "
              "(starter cases only, not a real-world guarantee)")


if __name__ == "__main__":
    main()
