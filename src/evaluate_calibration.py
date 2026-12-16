"""Measure confidence calibration on held-out data (Phase 2).

Usage:
    python -m src.evaluate_calibration

Honesty rules built into this script:
* The shipped models were refit on ALL labelled data, so scoring them
  on their own training holdouts would flatter them.  Instead this
  script retrains the *candidate* models exactly as training does
  (same splits, same seed, same weights) and measures calibration on
  the same unseen holdouts the published accuracy came from.
* It needs the raw training data cached under ``data/raw/`` (never
  shipped in the ZIP).  If a dataset is missing, that section reports
  ``unavailable`` with the reason instead of inventing numbers, and
  nothing is downloaded silently.
* Results land in ``reports/calibration.json``.  Calibration describes
  the probability estimates; it is not a truth guarantee and no
  recalibration is applied to the shipped model in this phase.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .calibration import calibration_metrics

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_PATH = BASE_DIR / "reports" / "calibration.json"
RAW_DIR = BASE_DIR / "data" / "raw"


def _real_probabilities(model, vectorizer, cleaned_texts):
    probabilities = model.predict_proba(vectorizer.transform(cleaned_texts))
    return probabilities[:, list(model.classes_).index(1)]


def english_calibration() -> dict:
    """Candidate English model on legacy test + current-news holdout."""
    required = [RAW_DIR / "fake_or_real_news.csv",
                RAW_DIR / "current_news_cache.json"]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        return {"status": "unavailable",
                "reason": f"raw training cache missing: {', '.join(missing)} "
                          "(run training once to cache it; see DATASET_GUIDE.md)"}
    import numpy as np
    from sklearn.model_selection import train_test_split

    from .current_data import collect_current_data
    from .preprocessing import clean_text, combine_headline_and_body
    from .train import (CURRENT_FAKE_CLAIM_WEIGHT, CURRENT_REAL_WEIGHT,
                        HF_WEIGHT, RANDOM_STATE, build_models,
                        build_vectorizer, clean_current, load_dataset,
                        load_hf_english, split_current_holdout)

    df = load_dataset(required[0])
    df["cleaned"] = [clean_text(combine_headline_and_body(title, text))
                     for title, text in zip(df["title"], df["text"])]
    df = df[df["cleaned"].str.strip() != ""].reset_index(drop=True)
    x_train, x_test, y_train, y_test = train_test_split(
        df["cleaned"], df["target"], test_size=0.20,
        stratify=df["target"], random_state=RANDOM_STATE)

    real_current, fake_claims = collect_current_data(refresh=False)
    real_train, real_holdout, fake_train, fake_holdout = \
        split_current_holdout(real_current, fake_claims)
    exclude = set(df["title"].str.lower().str.strip()) | {
        r["title"].lower().strip() for r in real_current + fake_claims}
    try:
        hf_texts, hf_labels, _ = load_hf_english(exclude)
    except Exception as exc:  # cache absent -> say so, do not download
        return {"status": "unavailable",
                "reason": f"Hugging Face sample cache unavailable ({exc}); "
                          "run python -m src.hf_data first"}

    texts = (list(x_train) + clean_current(real_train, True)
             + clean_current(fake_train, False) + hf_texts)
    labels = np.concatenate([
        np.asarray(y_train), np.ones(len(real_train)),
        np.zeros(len(fake_train)), np.asarray(hf_labels)])
    weights = np.concatenate([
        np.ones(len(x_train)),
        np.full(len(real_train), CURRENT_REAL_WEIGHT),
        np.full(len(fake_train), CURRENT_FAKE_CLAIM_WEIGHT),
        np.full(len(hf_texts), HF_WEIGHT)])
    vectorizer = build_vectorizer()
    features = vectorizer.fit_transform(texts)
    model = build_models()["Logistic Regression"]
    model.fit(features, labels, sample_weight=weights)

    legacy_p = _real_probabilities(model, vectorizer, list(x_test))
    current_texts = (clean_current(real_holdout, True)
                     + clean_current(fake_holdout, False))
    current_labels = [1] * len(real_holdout) + [0] * len(fake_holdout)
    current_p = _real_probabilities(model, vectorizer, current_texts)
    return {
        "status": "measured",
        "model": "Logistic Regression candidate (same recipe as training; "
                 "shipped model is refit on all data and is NOT scored "
                 "on its own training data here)",
        "legacy_test": calibration_metrics(
            [int(y) for y in y_test], [float(p) for p in legacy_p]),
        "current_holdout": calibration_metrics(
            current_labels, [float(p) for p in current_p]),
        "current_holdout_composition": {
            "real_articles": len(real_holdout),
            "fake_claims": len(fake_holdout),
            "note": "Fake side is short verified-false claims, not full "
                    "fake articles, so this calibration is easier than "
                    "judging full-length fake stories.",
        },
    }


def multilingual_calibration(code: str) -> dict:
    """Candidate Urdu/Punjabi model on its stratified held-out split."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    from .train_multilingual import LOADERS, SOURCES, prepare

    cache_files = {
        "ur": [RAW_DIR / "urdu_ax_to_grind.csv"],
        "pa": [RAW_DIR / "vishwas_punjabi.xlsx",
               RAW_DIR / "punjabi_real_train.csv",
               RAW_DIR / "punjabi_real_test.csv"],
    }[code]
    missing = [path.name for path in cache_files if not path.exists()]
    if missing:
        return {"status": "unavailable",
                "reason": f"raw training cache missing: {', '.join(missing)}"}
    texts, labels = prepare(LOADERS[code](), code)
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=SOURCES[code]["max_features"],
        min_df=2, max_df=0.90, sublinear_tf=True, token_pattern=r"[^ ]+")
    model = LogisticRegression(alpha=0.25, max_iter=1000,
                               class_weight="balanced")
    model.fit(vectorizer.fit_transform(x_train), y_train)
    probabilities = _real_probabilities(model, vectorizer, x_test)
    result = {
        "status": "measured",
        "model": "Logistic Regression candidate (same recipe as training)",
        "held_out": calibration_metrics(
            [int(y) for y in y_test], [float(p) for p in probabilities]),
    }
    if code == "pa":
        result["warning"] = (
            "Punjabi (Gurmukhi) data is small and source-mismatched "
            "(BBC articles vs fact-check claims); near-perfect scores "
            "here are a dataset shortcut, not real-world calibration.")
    return result


def build_report() -> dict:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "method": (
            "Candidate models retrained with the training recipe and "
            "scored only on unseen holdouts (legacy test split, "
            "current-news holdout, per-language stratified split). "
            "Brier: lower is better (0.25 = always 50%). ECE: weighted "
            "|predicted - observed| across 10 probability bins; lower "
            "is better. Calibration is measured, not applied: shipped "
            "probabilities are unchanged in this phase."),
        "english": english_calibration(),
        "urdu": multilingual_calibration("ur"),
        "punjabi": multilingual_calibration("pa"),
    }


def _summary_line(name: str, section: dict, key: str) -> str:
    if section.get("status") != "measured":
        return f"{name}: unavailable — {section.get('reason')}"
    metrics = section[key]
    return (f"{name}: n={metrics['samples']} "
            f"accuracy={metrics['accuracy_at_0_5']:.3f} "
            f"Brier={metrics['brier_score']:.4f} "
            f"ECE={metrics['expected_calibration_error']:.4f} "
            f"mean confidence={metrics['mean_confidence']:.3f}")


def main() -> None:
    report = build_report()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    english = report["english"]
    if english.get("status") == "measured":
        print(_summary_line("English legacy test", english, "legacy_test"))
        print(_summary_line("English current holdout", english,
                            "current_holdout"))
    else:
        print(_summary_line("English", english, "legacy_test"))
    print(_summary_line("Urdu held-out", report["urdu"], "held_out"))
    print(_summary_line("Punjabi held-out", report["punjabi"], "held_out"))
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
