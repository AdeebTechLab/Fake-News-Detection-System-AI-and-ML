"""Confidence-calibration measurement (Phase 2).

Calibration asks: when the model says "90% REAL", is it right about
90% of the time?  These pure functions measure that on held-out
probabilities.  They do not change the shipped model or its scores.

Definitions (binary, label 1 = REAL, p = predicted P(REAL)):
* Brier score: mean((p - label)^2).  Lower is better; 0 is perfect,
  0.25 is what always guessing 50% scores.
* ECE (expected calibration error): 10 equal-width probability bins;
  weighted average of |mean predicted p - observed REAL rate|.
  Lower is better; 0 is perfectly calibrated on those bins.
* Reliability table: per-bin count, mean predicted probability and
  observed REAL rate, so a human can see where the model is over- or
  under-confident instead of trusting one summary number.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def _validate(labels: Sequence[int], probabilities: Sequence[float]):
    if len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must have equal length")
    if not labels:
        raise ValueError("calibration needs at least one sample")
    clean_labels, clean_probs = [], []
    for label, probability in zip(labels, probabilities):
        if label not in (0, 1):
            raise ValueError("labels must be 0 (FAKE) or 1 (REAL)")
        value = float(probability)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("probabilities must be finite values in [0, 1]")
        clean_labels.append(int(label))
        clean_probs.append(value)
    return clean_labels, clean_probs


def reliability_table(labels, probabilities, bins: int = 10) -> list[dict]:
    labels, probabilities = _validate(labels, probabilities)
    if bins < 1:
        raise ValueError("bins must be positive")
    rows = []
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [(label, p) for label, p in zip(labels, probabilities)
                   if low <= p < high or (index == bins - 1 and p == 1.0)]
        count = len(members)
        rows.append({
            "bin_low": round(low, 3),
            "bin_high": round(high, 3),
            "count": count,
            "mean_predicted_real_probability": (
                round(sum(p for _, p in members) / count, 4)
                if count else None),
            "observed_real_rate": (
                round(sum(label for label, _ in members) / count, 4)
                if count else None),
        })
    return rows


def calibration_metrics(labels, probabilities, bins: int = 10) -> dict:
    labels, probabilities = _validate(labels, probabilities)
    table = reliability_table(labels, probabilities, bins=bins)
    total = len(labels)
    ece = sum(
        (row["count"] / total)
        * abs(row["mean_predicted_real_probability"]
              - row["observed_real_rate"])
        for row in table if row["count"])
    brier = sum((p - label) ** 2
                for label, p in zip(labels, probabilities)) / total
    # Log loss with clipping so one confident mistake is heavily, but
    # not infinitely, punished.
    eps = 1e-15
    log_loss = -sum(
        label * math.log(max(eps, min(1 - eps, p)))
        + (1 - label) * math.log(max(eps, min(1 - eps, 1 - p)))
        for label, p in zip(labels, probabilities)) / total
    accuracy = sum((p >= 0.5) == bool(label)
                   for label, p in zip(labels, probabilities)) / total
    mean_confidence = sum(max(p, 1 - p) for p in probabilities) / total
    return {
        "samples": total,
        "real_samples": sum(labels),
        "fake_samples": total - sum(labels),
        "accuracy_at_0_5": round(accuracy, 4),
        "mean_confidence": round(mean_confidence, 4),
        "brier_score": round(brier, 4),
        "expected_calibration_error": round(ece, 4),
        "log_loss": round(log_loss, 4),
        "bins": bins,
        "reliability_table": table,
    }
