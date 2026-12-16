import pytest

from src.transformer_experiment import (
    assert_no_leakage,
    classification_metrics,
    compare_metrics,
    environment_report,
    validate_rows,
)


def row(text, label="REAL", language="en"):
    return {"text": text, "label": label, "language": language,
            "source": "test", "published_at": "2026-12-16"}


def test_validate_rows_and_leakage_guard():
    train = validate_rows([row("A real news report with enough words here")], "train")
    test = validate_rows([row("A different report with enough words here", "FAKE")], "test")
    assert_no_leakage(train, test)
    with pytest.raises(ValueError, match="leakage"):
        assert_no_leakage(train, train)


def test_experiment_rejects_unsupported_language():
    with pytest.raises(ValueError, match="en or ur"):
        validate_rows([row("Some text with enough words for checking", language="hi")], "train")


def test_metrics_and_ship_gate_keep_baseline_without_clear_gain():
    baseline = classification_metrics([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    same = classification_metrics([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    decision = compare_metrics(baseline, same)
    assert baseline["balanced_accuracy"] == 1.0
    assert decision["decision"] == "keep_baseline"


def test_environment_report_does_not_change_shipped_model():
    report = environment_report()
    assert report["shipped_model_changed"] is False
    assert "torch" in report["optional_packages"]
