"""Train the Urdu and Punjabi (Gurmukhi) SignalLens models.

Run:  python -m src.train_multilingual

Datasets (downloaded to data/raw/, never shipped in the ZIP)
------------------------------------------------------------
* Urdu    -- Ax-to-Grind Urdu (10,083 labelled items, Arabic script)
             https://github.com/Sheetal83/Ax-to-Grind-Urdu-Dataset
* Punjabi -- Gurmukhi script only.  No clean single labelled Punjabi
             dataset was found, so this is built from two public parts:
             FAKE = viral-claim text from FactDrill's vishwas_punjabi
             file (Zenodo https://zenodo.org/records/5854856), and
             REAL = BBC Punjabi articles in the Hugging Face
             punjabi_news_classification corpus.  This is a small,
             source-mismatched dataset: treat the Punjabi model as
             experimental.  Shahmukhi Punjabi and Saraiki are NOT
             covered (they use Arabic script and would be read as Urdu).

For every language: de-duplicate, stratified 80/20 split, TF-IDF fitted
on the training split only, compare Logistic Regression vs Multinomial
Naive Bayes on the held-out split, then refit the winner on all data.
Scores written to models/metrics_multilingual.json are held-out scores.
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from .preprocessing import clean_text_language

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

SOURCES = {
    "ur": {
        "name": "Ax-to-Grind Urdu fake-news dataset",
        "source_url": "https://github.com/Sheetal83/Ax-to-Grind-Urdu-Dataset",
        "license": "Public research dataset (see repository); raw data not redistributed here",
        "max_features": 20000,
    },
    "pa": {
        "name": "FactDrill vishwas_punjabi claims (FAKE) + BBC Punjabi articles (REAL)",
        "source_url": "https://zenodo.org/records/5854856",
        "license": "FactDrill public dataset; BBC corpus via Hugging Face punjabi_news_classification; raw data not redistributed here",
        "max_features": 12000,
    },
}


def download(url: str, destination: Path) -> Path:
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {destination.name}")
    request = urllib.request.Request(url, headers={"User-Agent": "SignalLens-training"})
    with urllib.request.urlopen(request, timeout=300) as response:
        destination.write_bytes(response.read())
    return destination


# ----------------------------------------------------------------------
# Dataset loaders -> list of (text, label) with label 1=REAL, 0=FAKE
# ----------------------------------------------------------------------
def load_urdu() -> list[tuple[str, int]]:
    path = download(
        "https://raw.githubusercontent.com/Sheetal83/Ax-to-Grind-Urdu-Dataset/main/Combined%20.csv",
        RAW_DIR / "urdu_ax_to_grind.csv",
    )
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            label = str(row.get("Label") or "").strip().upper()
            text = str(row.get("News Items") or "").strip()
            if label in {"TRUE", "REAL"}:
                rows.append((text, 1))
            elif label == "FAKE":
                rows.append((text, 0))
    return rows



def _read_xlsx_rows(path: Path) -> list[dict[str, str]]:
    """Minimal .xlsx reader (stdlib only, first sheet)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in item.iter(
                    "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")))
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    table: list[list[str]] = []
    for row in sheet.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row"):
        cells: dict[int, str] = {}
        for cell in row.findall("m:c", ns):
            ref = cell.get("r", "")
            column = 0
            for char in ref:
                if char.isalpha():
                    column = column * 26 + (ord(char.upper()) - 64)
                else:
                    break
            value_node = cell.find("m:v", ns)
            inline = cell.find("m:is", ns)
            if inline is not None:
                value = "".join(t.text or "" for t in inline.iter(
                    "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"))
            elif value_node is None:
                value = ""
            elif cell.get("t") == "s":
                value = shared[int(value_node.text)]
            else:
                value = value_node.text or ""
            cells[column - 1] = value
        if cells:
            table.append([cells.get(i, "") for i in range(max(cells) + 1)])
    if not table:
        return []
    headers = table[0]
    return [dict(zip(headers, row + [""] * (len(headers) - len(row))))
            for row in table[1:]]


def _clean_punjabi_claim(text: str) -> str:
    """Remove fact-check framing so the model learns the claim, not the
    fact-checker's boilerplate ('Vishvas team investigated... is fake')."""
    text = re.sub(r"^\s*\u0a28\u0a35\u0a40\u0a02 \u0a26\u0a3f\u0a71\u0a32\u0a40 \(\u0a35\u0a3f\u0a36\u0a35\u0a3e\u0a38 \u0a1f\u0a40\u0a2e\)।", " ", text)
    sentences = re.split(r"(?<=[।.])\s+", text)
    kept = [s for s in sentences
            if "\u0a35\u0a3f\u0a36\u0a35\u0a3e\u0a38" not in s and "\u0a2b\u0a30\u0a1c\u0a3c\u0a40 \u0a39\u0a48" not in s
            and "\u0a2a\u0a5c\u0a24\u0a3e\u0a32" not in s and "\u0a35\u0a3e\u0a07\u0a30\u0a32 \u0a39\u0a4b \u0a30\u0a3f\u0a39\u0a3e \u0a26\u0a3e\u0a05\u0a35\u0a3e" not in s]
    return " ".join(kept).strip()


def load_punjabi() -> list[tuple[str, int]]:
    fake_path = download(
        "https://zenodo.org/api/records/5854856/files/vishwas_punjabi.xlsx/content",
        RAW_DIR / "vishwas_punjabi.xlsx",
    )
    rows: list[tuple[str, int]] = []
    for row in _read_xlsx_rows(fake_path):
        claim = _clean_punjabi_claim(str(row.get("claim") or ""))
        if len(claim.split()) >= 15:
            rows.append((claim, 0))
    for split in ("train", "test"):
        path = download(
            "https://huggingface.co/datasets/mlexplorer008/"
            f"punjabi_news_classification/resolve/main/{split}.csv",
            RAW_DIR / f"punjabi_real_{split}.csv",
        )
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                article = str(row.get("article") or "")
                article = re.sub(r"\u0a08\u0a2e\u0a47\u0a32|\u0a38\u0a3e\u0a02\u0a1d\u0a3e \u0a15\u0a30\u0a4b|\u0a32\u0a3f\u0a70\u0a15 \u0a28\u0a42\u0a70 \u0a15\u0a3e\u0a2a\u0a40 \u0a15\u0a30\u0a4b|\u0a2c\u0a40\u0a2c\u0a40\u0a38\u0a40 \u0a2a\u0a71\u0a24\u0a30\u0a15\u0a3e\u0a30",
                                 " ", article)
                words = article.split()
                if len(words) >= 40:
                    # Cap length so REAL is not trivially separable from
                    # the shorter FAKE claims by size alone.
                    rows.append((" ".join(words[:220]), 1))
    return rows


LOADERS = {"ur": load_urdu, "pa": load_punjabi}
LANGUAGE_NAMES = {"ur": "Urdu", "pa": "Punjabi (Gurmukhi)"}
SCRIPTS = {"ur": "Arabic (Nastaliq)", "pa": "Gurmukhi"}


def prepare(rows: list[tuple[str, int]], code: str) -> tuple[list[str], list[int]]:
    seen: set[str] = set()
    texts, labels = [], []
    for text, label in rows:
        cleaned = clean_text_language(text, code)
        if len(cleaned.split()) < 8 or cleaned in seen:
            continue
        seen.add(cleaned)
        texts.append(cleaned)
        labels.append(label)
    return texts, labels


def train_language(code: str) -> dict:
    raw_rows = LOADERS[code]()
    texts, labels = prepare(raw_rows, code)
    distribution = {"REAL": labels.count(1), "FAKE": labels.count(0)}
    print(f"{code}: {len(raw_rows)} raw -> {len(texts)} used {distribution}")

    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=SOURCES[code]["max_features"],
        min_df=2, max_df=0.90, sublinear_tf=True,
        token_pattern=r"[^ ]+")
    train_features = vectorizer.fit_transform(x_train)
    test_features = vectorizer.transform(x_test)

    candidates = {
        "Logistic Regression": LogisticRegression(
            alpha=0.25, max_iter=1000, class_weight="balanced"),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
    }
    compared = []
    fitted = {}
    for name, model in candidates.items():
        started = time.perf_counter()
        model.fit(train_features, y_train)
        predicted = model.predict(test_features)
        compared.append({
            "model": name,
            "accuracy": round(float(accuracy_score(y_test, predicted)), 4),
            "precision_macro": round(float(precision_score(y_test, predicted, average="macro")), 4),
            "recall_macro": round(float(recall_score(y_test, predicted, average="macro")), 4),
            "f1_macro": round(float(f1_score(y_test, predicted, average="macro")), 4),
            "confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
            "training_time_seconds": round(time.perf_counter() - started, 2),
        })
        fitted[name] = model
        print(f"  {name}: accuracy={compared[-1]['accuracy']:.4f} "
              f"f1={compared[-1]['f1_macro']:.4f}")

    best = max(compared, key=lambda row: row["f1_macro"])
    # Refit the winner on all data for deployment; reported scores stay
    # the held-out ones above.
    final_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=SOURCES[code]["max_features"],
        min_df=2, max_df=0.90, sublinear_tf=True,
        token_pattern=r"[^ ]+")
    all_features = final_vectorizer.fit_transform(texts)
    final_model = candidates[best["model"]].__class__(
        **candidates[best["model"]].get_params())
    final_model.fit(all_features, labels)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODELS_DIR / f"{code}_model.pkl")
    joblib.dump(final_vectorizer, MODELS_DIR / f"{code}_vectorizer.pkl")

    report = classification_report(
        y_test, fitted[best["model"]].predict(test_features),
        target_names=["FAKE", "REAL"], output_dict=True)
    return {
        "code": code,
        "language": LANGUAGE_NAMES[code],
        "script": SCRIPTS[code],
        "dataset": {
            "name": SOURCES[code]["name"],
            "source_url": SOURCES[code]["source_url"],
            "license": SOURCES[code]["license"],
            "raw_rows": len(raw_rows),
            "articles_used": len(texts),
            "class_distribution": distribution,
        },
        "best_model": best["model"],
        "feature_extraction": (
            f"TF-IDF (unigrams + bigrams, max {SOURCES[code]['max_features']:,} features)"),
        "vocabulary_size": len(final_vectorizer.vocabulary_),
        "train_size": len(x_train),
        "test_size": len(x_test),
        "models_compared": compared,
        "best_model_holdout_metrics": {
            key: best[key] for key in
            ("accuracy", "precision_macro", "recall_macro", "f1_macro",
             "confusion_matrix")
        },
        "classification_report": report,
    }


def main() -> None:
    results = {code: train_language(code) for code in ("ur", "pa")}
    payload = {
        "project": "SignalLens — multilingual models",
        "evaluation_protocol": (
            "Per language: de-duplicated, stratified 80/20 split; TF-IDF "
            "fitted on the training split only; scores are held-out test "
            "results. Shipped models were then refit on the full data."),
        "languages": results,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (MODELS_DIR / "metrics_multilingual.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORTS_DIR / "multilingual_model_comparison.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["language", "model", "accuracy", "precision_macro",
                         "recall_macro", "f1_macro", "selected"])
        for code, result in results.items():
            for row in result["models_compared"]:
                writer.writerow([result["language"], row["model"], row["accuracy"],
                                 row["precision_macro"], row["recall_macro"],
                                 row["f1_macro"],
                                 row["model"] == result["best_model"]])
    lines = []
    for result in results.values():
        lines.append(f"=== {result['language']} — {result['best_model']} (held-out) ===")
        lines.append(json.dumps(result["classification_report"],
                                ensure_ascii=False, indent=2))
        lines.append(f"Confusion matrix [FAKE, REAL]: "
                     f"{result['best_model_holdout_metrics']['confusion_matrix']}\n")
    (REPORTS_DIR / "multilingual_classification_reports.txt").write_text(
        "\n".join(lines), encoding="utf-8")
    print("Saved models + metrics_multilingual.json + reports/")


if __name__ == "__main__":
    main()
