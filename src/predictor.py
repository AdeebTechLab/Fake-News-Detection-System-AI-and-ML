"""Load the trained models once and serve predictions with explanations.

One lightweight TF-IDF model per language: English (original), Urdu
and Punjabi.  The language is detected from the script
of the submitted text and routed to the matching model.

Honest uncertainty: when the top probability is below 0.65 the verdict
is "Uncertain — verify" instead of a big Real/Fake headline.  The same
applies to short inputs (headline-only, social posts, under 60 words):
the model was trained on full articles, so an extreme score on a
short announcement is a pattern opinion with low reliability, never a
final answer.  The ``prediction`` field still carries the leaning
class for backward compatibility; ``verdict_status``/``leaning`` say
what to show, and the probabilities themselves are never altered.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .content_signals import analyse_content
from .preprocessing import (
    LANGUAGES,
    clean_text_language,
    combine_headline_and_body,
    detect_language,
    display_term_map,
    text_statistics,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.pkl"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"
MULTILINGUAL_METRICS_PATH = MODELS_DIR / "metrics_multilingual.json"

LABEL_NAMES = {0: "FAKE", 1: "REAL"}
UNCERTAIN_THRESHOLD = 0.65


class ModelNotReadyError(RuntimeError):
    """Raised when the trained artefacts are missing."""


def verdict_for(confidence: float, predicted_label: int) -> tuple[str, str, str]:
    """Return (verdict, verdict_status, leaning) for a probability.

    Below the threshold the honest headline is "Uncertain — verify";
    the leaning class is still reported so the bars make sense.
    """
    leaning = LABEL_NAMES[predicted_label]
    if confidence < UNCERTAIN_THRESHOLD:
        return "Uncertain — verify", "uncertain", leaning
    verdict = "Real News" if predicted_label == 1 else "Fake News"
    return verdict, "confident", leaning


class _LanguageModel:
    def __init__(self, code: str, model_path: Path, vectorizer_path: Path,
                 metrics: dict[str, Any]) -> None:
        self.code = code
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        self.metrics = metrics
        self.feature_names = self.vectorizer.get_feature_names_out()

    @property
    def accuracy(self) -> float | None:
        # English now reports its current-news holdout score (balanced
        # accuracy on unseen recent real articles + newest fake
        # claims); other languages report their dataset holdout.
        current = self.metrics.get("current_holdout") or {}
        if current.get("balanced_accuracy") is not None:
            return current["balanced_accuracy"]
        holdout = self.metrics.get("best_model_holdout_metrics") or {}
        return holdout.get("accuracy")


class NewsPredictor:
    """Routes text to the English/Urdu/Punjabi model by script.

    Models are loaded a single time when the Flask app starts, never
    per-request.
    """

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        vectorizer_path: Path = VECTORIZER_PATH,
        metrics_path: Path = METRICS_PATH,
    ) -> None:
        if not model_path.exists() or not vectorizer_path.exists():
            raise ModelNotReadyError(
                "Trained model files are missing. Run: python -m src.train"
            )
        english_metrics: dict[str, Any] = {}
        if metrics_path.exists():
            english_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.models: dict[str, _LanguageModel] = {
            "en": _LanguageModel("en", model_path, vectorizer_path, english_metrics)
        }
        self.multilingual_metrics: dict[str, Any] = {}
        if MULTILINGUAL_METRICS_PATH.exists():
            self.multilingual_metrics = json.loads(
                MULTILINGUAL_METRICS_PATH.read_text(encoding="utf-8"))
        for code, lang_metrics in (
                self.multilingual_metrics.get("languages") or {}).items():
            if code not in ("ur", "pa"):
                continue
            model_file = MODELS_DIR / f"{code}_model.pkl"
            vectorizer_file = MODELS_DIR / f"{code}_vectorizer.pkl"
            if model_file.exists() and vectorizer_file.exists():
                self.models[code] = _LanguageModel(
                    code, model_file, vectorizer_file, lang_metrics)

        # Backward-compatible combined metrics for the template/API:
        # English fields stay at the top level, every language is listed
        # under "languages".
        self.metrics: dict[str, Any] = dict(english_metrics)
        self.metrics["languages"] = [
            self._language_summary(code) for code in ("en", "ur", "pa")
            if code in self.models
        ]
        self.metrics["multilingual_evaluation_protocol"] = (
            self.multilingual_metrics.get("evaluation_protocol"))

    # ------------------------------------------------------------------
    def _language_summary(self, code: str) -> dict[str, Any]:
        model = self.models[code]
        metrics = model.metrics
        dataset = metrics.get("dataset") or {}
        return {
            "code": code,
            "language": LANGUAGES[code]["name"],
            "native_name": LANGUAGES[code]["native_name"],
            "script": LANGUAGES[code]["script"],
            "best_model": metrics.get("best_model"),
            "accuracy": model.accuracy,
            "articles_used": dataset.get("articles_used"),
            "class_distribution": dataset.get("class_distribution"),
            "test_size": metrics.get("test_size"),
            "dataset_name": dataset.get("name"),
            "dataset_source_url": dataset.get("source_url"),
            "models_compared": metrics.get("models_compared"),
            "current_holdout": metrics.get("current_holdout"),
            "current_holdout_legacy_only_baseline": metrics.get(
                "current_holdout_legacy_only_baseline"),
        }

    def language_summaries(self) -> list[dict[str, Any]]:
        return self.metrics["languages"]

    # ------------------------------------------------------------------
    def predict(self, headline: str, body: str,
                content_type: str = "article") -> dict[str, Any]:
        started = time.perf_counter()
        combined = combine_headline_and_body(headline, body)
        detected = detect_language(combined)
        if (detected.get("unsupported_count", 0) >= 30
                or detected.get("unsupported_share", 0) >= 0.20):
            raise ValueError(
                "That language is not supported yet. Paste the story in "
                "English, Urdu or Punjabi instead."
            )
        if detected["roman_urdu_likely"]:
            raise ValueError(
                "This looks like Roman Urdu, which SignalLens cannot check "
                "yet. Paste the story in Urdu script, English or "
                "Punjabi instead."
            )
        code = detected["code"]
        if code not in self.models:
            raise ValueError(
                "That language is not supported yet. Paste the story in "
                "English, Urdu or Punjabi instead."
            )
        language_model = self.models[code]
        cleaned = clean_text_language(combined, code)
        if not cleaned:
            raise ValueError(
                "No usable words were found. Paste a longer news article "
                "or headline in English, Urdu or Punjabi."
            )

        features = language_model.vectorizer.transform([cleaned])
        if features.nnz == 0:
            raise ValueError(
                "None of these words appear in the model's vocabulary. "
                f"Try a fuller {LANGUAGES[code]['name']} news article."
            )

        probabilities = self._class_probabilities(language_model, features)
        fake_probability = float(probabilities.get(0, 0.0))
        real_probability = float(probabilities.get(1, 0.0))
        predicted_label = 1 if real_probability >= fake_probability else 0
        confidence = max(fake_probability, real_probability)
        verdict, verdict_status, leaning = verdict_for(confidence, predicted_label)

        stats = text_statistics(combined)
        content = analyse_content(headline, body, code, content_type)
        # Short-input cap: reliability was already "Low" for these,
        # but the headline still showed a confident Real/Fake.  A
        # 58-word scheme announcement scoring 92% fake-style while
        # trusted outlets reported it is exactly the failure this
        # prevents.  Probabilities stay untouched; only the
        # presented verdict becomes Uncertain.
        short_input = (
            content["input_kind"] in {"headline_only", "short_text",
                                      "social_post"}
            or stats["word_count"] < 60)
        verdict_reason = None
        if short_input and verdict_status == "confident":
            verdict, verdict_status = "Uncertain — verify", "uncertain"
            verdict_reason = "short_input"
        elif verdict_status == "uncertain":
            verdict_reason = "close_call"
        warnings: list[str] = []
        if verdict_reason == "short_input":
            warnings.append(
                "Short text: this is an announcement-length input, and "
                "the model was trained on full articles. Its style "
                f"score (leaning {leaning.lower()}) has low reliability "
                "here, so the verdict is Uncertain — read the live "
                "evidence check instead of the percentage."
            )
        elif verdict_status == "uncertain":
            warnings.append(
                "Too close to call: the writing sits between real-style and "
                f"fake-style (leaning {leaning.lower()}). Treat this as "
                "unverified and check a trusted outlet before sharing."
            )
        if content["input_kind"] == "headline_only":
            warnings.append(
                "Headline only: no article body was checked. A headline "
                "alone is weak evidence — paste the full article or open "
                "the original source before deciding."
            )
        elif content["is_short"] and verdict_reason != "short_input":
            warnings.append(
                "Short text: the model was trained on full articles, so a "
                "short headline or social-media post result is less "
                "reliable. Look for the full report from a named source."
            )
        elif (content["input_kind"] == "short_article"
              and verdict_reason != "short_input"):
            warnings.append(
                "Short article: under 120 words, so the style score is "
                "weaker than on a full report. The live evidence check "
                "matters more than the percentage here."
            )
        if content["headline_signal_count"] >= 2:
            warnings.append(
                "Misleading-headline patterns were found (see headline "
                "signals). They do not change the model score and do not "
                "prove the story false, but they are a reason to verify."
            )
        if detected["mixed"]:
            warnings.append(
                "Mixed-language text: only the dominant script "
                f"({detected['script']}) was checked."
            )
        if code == "ur":
            warnings.append(
                "Arabic-script text is checked with the Urdu model. "
                "Shahmukhi Punjabi and Saraiki use a similar script and "
                "are not separately supported yet."
            )
        if code == "pa":
            warnings.append(
                "Punjabi support is new and trained on a small "
                "dataset, so treat this result with extra care. Word "
                "signals are hidden for this language. Shahmukhi "
                "Punjabi is not covered."
            )
        if content_type == "youtube_transcript":
            warnings.append(
                "This is a spoken transcript, not a written news article. "
                "The models learned from written news, so speech results "
                "are weaker — a real speech can read as fake-style."
            )

        accuracy = language_model.accuracy
        return {
            "prediction": LABEL_NAMES[predicted_label],
            "verdict": verdict,
            "verdict_status": verdict_status,
            "verdict_reason": verdict_reason,
            "leaning": leaning,
            "confidence": round(confidence, 4),
            "confidence_percent": round(confidence * 100, 1),
            "probabilities": {
                "real": round(real_probability, 4),
                "fake": round(fake_probability, 4),
            },
            "language": {
                "code": code,
                "name": LANGUAGES[code]["name"],
                "native_name": LANGUAGES[code]["native_name"],
                "script": LANGUAGES[code]["script"],
                "script_share": detected["script_share"],
                "mixed": detected["mixed"],
                "model_accuracy": accuracy,
                "model_accuracy_percent": (
                    round(accuracy * 100, 1) if accuracy is not None else None),
            },
            "content_type": content_type,
            "content_analysis": content,
            "risk_level": ("Uncertain — verify"
                           if verdict_status == "uncertain"
                           else self._risk_level(predicted_label,
                                                 confidence)),
            "reliability": self._reliability(
                stats["word_count"], confidence, content_type,
                content["input_kind"]),
            "top_signals": ([] if code == "pa" else self._top_signals(
                language_model, features, predicted_label, combined)),
            "signals_hidden": code == "pa",
            "statistics": stats,
            "warnings": warnings,
            "model_name": language_model.metrics.get(
                "best_model", type(language_model.model).__name__),
            "processing_time_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _class_probabilities(language_model: _LanguageModel, features) -> dict[int, float]:
        model = language_model.model
        if hasattr(model, "predict_proba"):
            raw = model.predict_proba(features)[0]
            return {int(label): float(prob)
                    for label, prob in zip(model.classes_, raw)}
        label = int(model.predict(features)[0])
        return {label: 1.0, 1 - label: 0.0}

    def _top_signals(self, language_model: _LanguageModel, features,
                     predicted_label: int, source_text: str = "", limit: int = 8):
        """Words that pushed the decision most strongly.

        For linear models the contribution of a word is
        ``tfidf_value x coefficient``; for Naive Bayes it is the
        log-probability difference between the two classes.  Only words
        actually present in the submitted article are reported, in their
        original script.
        """
        model = language_model.model
        row = features.tocsr()[0]
        indices, values = row.indices, row.data
        if len(indices) == 0:
            return []

        weights: np.ndarray | None = None
        if hasattr(model, "coef_"):
            coef = np.asarray(model.coef_)
            weights = coef[0] if coef.ndim == 2 else coef
        elif hasattr(model, "feature_log_prob_"):
            log_prob = np.asarray(model.feature_log_prob_)
            class_order = list(model.classes_)
            weights = log_prob[class_order.index(1)] - log_prob[class_order.index(0)]
        elif hasattr(model, "feature_importances_"):
            weights = np.asarray(model.feature_importances_)

        if weights is None or len(weights) != len(language_model.feature_names):
            return []

        # English features are stems; map back to the user's own words.
        # Other languages keep original-script terms as-is.
        display = display_term_map(source_text) if language_model.code == "en" else {}
        contributions = values * weights[indices]
        order = np.argsort(-np.abs(contributions))[:limit]
        signals = []
        for pos in order:
            contribution = float(contributions[pos])
            if contribution == 0:
                continue
            term = str(language_model.feature_names[indices[pos]])
            signals.append(
                {
                    "term": " ".join(display.get(part, part) for part in term.split()),
                    "stem": term,
                    "direction": "REAL" if contribution > 0 else "FAKE",
                    "supports_prediction": (contribution > 0)
                    == (predicted_label == 1),
                    "weight": round(abs(contribution), 4),
                }
            )
        return signals

    @staticmethod
    def _risk_level(predicted_label: int, confidence: float) -> str:
        if confidence < UNCERTAIN_THRESHOLD:
            return "Uncertain — verify"
        if predicted_label == 1:
            return "Low risk" if confidence >= 0.8 else "Verify before sharing"
        if confidence >= 0.85:
            return "High risk"
        return "Elevated risk"

    @staticmethod
    def _reliability(word_count: int, confidence: float,
                     content_type: str = "article",
                     input_kind: str = "") -> str:
        if input_kind in {"headline_only", "short_text", "social_post"}:
            return "Low"
        if content_type == "youtube_transcript":
            # Speech is out-of-domain for every model here.
            return "Low" if confidence < 0.8 else "Medium"
        if word_count >= 150 and confidence >= 0.8:
            return "High"
        if word_count >= 60 and confidence >= 0.65:
            return "Medium"
        return "Low"
