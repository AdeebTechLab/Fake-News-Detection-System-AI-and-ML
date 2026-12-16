"""Optional million-parameter transformer experiment for SignalLens.

This module does NOT change the shipped TF-IDF + Logistic Regression
model.  It is a controlled experiment scaffold:

* dataset rows are not model parameters;
* a transformer is trained only when optional dependencies and a GPU
  (or a deliberate CPU override) are available;
* English and Urdu are evaluated separately on frozen, unseen holdouts;
* a transformer may replace the baseline only if it beats that baseline
  on the same holdout by the decision gate in ``compare_metrics``;
* no raw dataset and no fine-tuned weights are shipped in the ZIP.

Input CSV columns: ``text,label,language,source,published_at`` where
label is REAL/FAKE (or 1/0) and language is en/ur.  Punjabi is excluded
from this experiment so its experimental model and display rules stay
unchanged.  Roman Urdu rows must not be labelled ``ur``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from .calibration import calibration_metrics

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_PATH = BASE_DIR / "reports" / "transformer_experiment.json"
DEFAULT_MODEL = "microsoft/mdeberta-v3-base"
LIGHTER_MODEL = "distilbert/distilbert-base-multilingual-cased"
SAFE_SUBSTITUTE_MODEL = "FacebookAI/xlm-roberta-base"
LANGUAGES = {"en", "ur"}
LABELS = {"FAKE": 0, "REAL": 1, "0": 0, "1": 1}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return re.sub(r"\s+", " ", text).strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def validate_rows(rows: list[dict], split_name: str) -> list[dict]:
    """Validate and normalise experiment rows; raise on unsafe data."""
    clean: list[dict] = []
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        text = str(row.get("text") or "").strip()
        label_raw = str(row.get("label") or "").strip().upper()
        language = str(row.get("language") or "").strip().lower()
        if len(text.split()) < 5:
            raise ValueError(f"{split_name} row {index}: text is too short")
        if label_raw not in LABELS:
            raise ValueError(f"{split_name} row {index}: label must be REAL/FAKE")
        if language not in LANGUAGES:
            raise ValueError(
                f"{split_name} row {index}: language must be en or ur; "
                "this experiment does not add Hindi, Punjabi or Roman Urdu")
        digest = text_hash(text)
        if digest in seen:
            raise ValueError(f"{split_name} row {index}: duplicate text")
        seen.add(digest)
        clean.append({
            "text": text,
            "label": LABELS[label_raw],
            "language": language,
            "source": str(row.get("source") or "unknown").strip() or "unknown",
            "published_at": str(row.get("published_at") or "").strip(),
            "text_sha256": digest,
        })
    if not clean:
        raise ValueError(f"{split_name} split is empty")
    return clean


def assert_no_leakage(train_rows: list[dict], test_rows: list[dict]) -> None:
    overlap = ({r["text_sha256"] for r in train_rows}
               & {r["text_sha256"] for r in test_rows})
    if overlap:
        raise ValueError(
            f"train/test leakage: {len(overlap)} identical texts in both splits")


def split_summary(rows: list[dict]) -> dict:
    return {
        "rows": len(rows),
        "by_language": dict(sorted(Counter(r["language"] for r in rows).items())),
        "by_label": {
            "FAKE": sum(r["label"] == 0 for r in rows),
            "REAL": sum(r["label"] == 1 for r in rows),
        },
        "sources": dict(sorted(Counter(r["source"] for r in rows).items())),
    }


def classification_metrics(labels: list[int], probabilities: list[float]) -> dict:
    """Binary metrics plus calibration and wrong-confident rate."""
    if len(labels) != len(probabilities) or not labels:
        raise ValueError("labels/probabilities must be non-empty and equal length")
    predictions = [1 if p >= 0.5 else 0 for p in probabilities]
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))

    def ratio(num: int, den: int) -> float:
        return round(num / den, 4) if den else 0.0

    real_recall = ratio(tp, tp + fn)
    fake_recall = ratio(tn, tn + fp)
    real_precision = ratio(tp, tp + fp)
    fake_precision = ratio(tn, tn + fn)

    def f1(precision: float, recall: float) -> float:
        return round(2 * precision * recall / (precision + recall), 4) \
            if precision + recall else 0.0

    wrong_confident = sum(
        (max(p, 1 - p) >= 0.65) and ((p >= 0.5) != bool(y))
        for y, p in zip(labels, probabilities))
    calibration = calibration_metrics(labels, probabilities)
    return {
        "samples": len(labels),
        "accuracy": ratio(tp + tn, len(labels)),
        "balanced_accuracy": round((real_recall + fake_recall) / 2, 4),
        "macro_f1": round((f1(real_precision, real_recall)
                           + f1(fake_precision, fake_recall)) / 2, 4),
        "real_recall": real_recall,
        "fake_recall": fake_recall,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "wrong_confident_rate_at_65": ratio(wrong_confident, len(labels)),
        "brier_score": calibration["brier_score"],
        "expected_calibration_error": calibration["expected_calibration_error"],
    }


def compare_metrics(baseline: dict, candidate: dict) -> dict:
    """Ship gate: same holdout, clear gain, no worse confident errors."""
    reasons = []
    if candidate["samples"] != baseline["samples"]:
        reasons.append("different holdout sample counts")
    if candidate["macro_f1"] < baseline["macro_f1"] + 0.01:
        reasons.append("macro F1 gain is under 1 percentage point")
    if candidate["balanced_accuracy"] < baseline["balanced_accuracy"] + 0.01:
        reasons.append("balanced accuracy gain is under 1 percentage point")
    if candidate["wrong_confident_rate_at_65"] > baseline["wrong_confident_rate_at_65"]:
        reasons.append("wrong-confident rate is worse")
    return {
        "decision": "candidate_passes_gate" if not reasons else "keep_baseline",
        "reasons": reasons,
        "note": "Passing one holdout is not proof of 100% or live accuracy.",
    }


def environment_report() -> dict:
    packages = {name: bool(importlib.util.find_spec(name))
                for name in ("torch", "transformers", "datasets", "accelerate")}
    gpu = shutil.which("nvidia-smi") is not None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "gpu_tool_present": gpu,
        "optional_packages": packages,
        "training_ready": bool(gpu and packages["torch"] and packages["transformers"]),
        "shipped_model_changed": False,
    }


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_report(report: dict, path: Path = REPORT_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path


def train_transformer(train_rows, test_rows, model_name: str,
                      output_dir: Path, epochs: float = 2.0,
                      allow_cpu: bool = False) -> dict:
    """Fine-tune only in an explicitly prepared optional environment."""
    env = environment_report()
    if not env["optional_packages"]["torch"] or not env["optional_packages"]["transformers"]:
        raise RuntimeError(
            "Optional transformer packages are missing. Install "
            "requirements-transformer.txt in a separate environment/Colab; "
            "the shipped SignalLens model remains unchanged.")
    if not env["gpu_tool_present"] and not allow_cpu:
        raise RuntimeError(
            "No GPU detected. XLM-R training on CPU is not the default; "
            "use Colab/GPU or pass --allow-cpu knowingly for a tiny smoke run.")

    # Lazy imports keep normal SignalLens startup light.
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def encode(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    # Variable-length tokenized sequences must be padded per batch;
    # the default collator stacks raw lists and raises ValueError
    # ("expected sequence of length ... at dim 1"). Drop raw text /
    # metadata columns so only model inputs + label remain.
    _keep = {"input_ids", "attention_mask", "token_type_ids", "label"}
    train_ds = Dataset.from_list(train_rows).map(encode, batched=True)
    test_ds = Dataset.from_list(test_rows).map(encode, batched=True)
    train_ds = train_ds.remove_columns(
        [c for c in train_ds.column_names if c not in _keep])
    test_ds = test_ds.remove_columns(
        [c for c in test_ds.column_names if c not in _keep])
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2,
        id2label={0: "FAKE", 1: "REAL"}, label2id={"FAKE": 0, "REAL": 1})
    args = TrainingArguments(
        output_dir=str(output_dir), per_device_train_batch_size=8,
        per_device_eval_batch_size=16, num_train_epochs=epochs,
        learning_rate=2e-5, weight_decay=0.01, eval_strategy="epoch",
        save_strategy="no", report_to=[], seed=42,
        fp16=torch.cuda.is_available())
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=test_ds, data_collator=data_collator)
    trainer.train()
    logits = trainer.predict(test_ds).predictions
    probabilities = torch.softmax(torch.tensor(logits), dim=1)[:, 1].tolist()
    by_language = {}
    for language in sorted(LANGUAGES):
        idx = [i for i, r in enumerate(test_rows) if r["language"] == language]
        if idx:
            by_language[language] = classification_metrics(
                [test_rows[i]["label"] for i in idx],
                [probabilities[i] for i in idx])
    return {
        "status": "trained_experiment_only",
        "model": model_name,
        "parameters_note": "Count parameters from the loaded model; do not infer accuracy from size.",
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "train": split_summary(train_rows),
        "test": split_summary(test_rows),
        "overall": classification_metrics(
            [r["label"] for r in test_rows], probabilities),
        "by_language": by_language,
        "shipped_model_changed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-env", action="store_true")
    parser.add_argument("--train-csv", type=Path)
    parser.add_argument("--test-csv", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path,
                        default=BASE_DIR / "models" / "transformer-experiment")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if args.check_env or not (args.train_csv and args.test_csv):
        report = {
            "status": "not_trained",
            "recommended_first_model": DEFAULT_MODEL,
            "lighter_fallback": LIGHTER_MODEL,
            "environment": environment_report(),
            "decision_rule": "Keep TF-IDF + Logistic Regression unless the transformer beats it on the same frozen English and Urdu holdouts.",
            "accuracy_claim": None,
        }
        print(json.dumps(report, indent=2))
        return 0

    train_rows = validate_rows(load_csv(args.train_csv), "train")
    test_rows = validate_rows(load_csv(args.test_csv), "test")
    assert_no_leakage(train_rows, test_rows)
    if args.validate_only:
        print(json.dumps({"train": split_summary(train_rows),
                          "test": split_summary(test_rows)}, indent=2))
        return 0
    report = train_transformer(
        train_rows, test_rows, args.model, args.output_dir,
        epochs=args.epochs, allow_cpu=args.allow_cpu)
    write_report(report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
