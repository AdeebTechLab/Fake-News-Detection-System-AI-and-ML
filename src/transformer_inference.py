"""Optional local transformer second opinion for SignalLens Deep Check.

The shipped model stays TF-IDF + Logistic Regression.  This module only
runs when a *locally trained* transformer folder (from the Colab
notebook) is present on this machine AND the optional torch /
transformers packages are installed.  No weights are shipped in the
ZIP, nothing is downloaded at inference time (``local_files_only``),
and every failure degrades to an honest "unavailable" status instead
of breaking the normal check or Deep Check.

The transformer score is a second writing-pattern opinion.  It is not
factual proof, it never replaces the TF-IDF verdict, and CrewAI agents
must not use it as evidence for or against a claim.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import threading
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Where a trained Colab output folder may be placed locally.  The
# Colab ZIP extracts to ``signallens-transformer-output/`` in the
# project root; ``models/transformer/`` is the tidy alternative.
DEFAULT_DIRS = (
    BASE_DIR / "signallens-transformer-output",
    BASE_DIR / "models" / "transformer",
    BASE_DIR / "models" / "transformer-experiment",
)

SUPPORTED_LANGUAGES = {"en", "ur"}
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json",
                    "spiece.model", "sentencepiece.bpe.model",
                    "vocab.txt", "vocab.json")
_REMOVED_SCRIPT_RE = re.compile("[\u0900-\u097f\ua8e0-\ua8ff\u0a00-\u0a7f]+")

_lock = threading.Lock()
_loaded: dict = {}


def _enabled() -> bool:
    return os.environ.get("SIGNALLENS_TRANSFORMER", "1").strip() != "0"


def _candidate_dirs() -> list[Path]:
    env_dir = os.environ.get("SIGNALLENS_TRANSFORMER_DIR", "").strip()
    dirs = [Path(env_dir).expanduser()] if env_dir else []
    return dirs + [d for d in DEFAULT_DIRS if d not in dirs]


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _inspect_dir(path: Path) -> dict | None:
    """Return folder facts if it looks like a trained model, else None."""
    if not path.is_dir():
        return None
    config = _read_json(path / "config.json")
    if not config:
        return None
    weights = next((name for name in _WEIGHT_FILES
                    if (path / name).is_file()), None)
    tokenizer = next((name for name in _TOKENIZER_FILES
                      if (path / name).is_file()), None)
    if not weights or not tokenizer:
        return None
    labels = {str(k): str(v).strip().upper()
              for k, v in (config.get("id2label") or {}).items()}
    if set(labels.values()) != {"FAKE", "REAL"}:
        return None
    metrics = _read_json(path / "metrics.json")
    try:
        rel = str(path.relative_to(BASE_DIR))
    except ValueError:
        rel = path.name  # never expose an absolute local path
    return {
        "dir": path,
        "location": rel,
        "model": str(metrics.get("model")
                     or config.get("_name_or_path") or "local transformer"),
        "parameter_count": metrics.get("parameter_count"),
        "labels": labels,
    }


def _find_model() -> dict | None:
    for path in _candidate_dirs():
        found = _inspect_dir(path)
        if found:
            return found
    return None


def transformer_status() -> dict:
    """Setup state for health/UI.  Filesystem only; loads no weights."""
    packages = {name: importlib.util.find_spec(name) is not None
                for name in ("torch", "transformers")}
    found = _find_model() if _enabled() else None
    if not _enabled():
        state, reason = "disabled", "Turned off with SIGNALLENS_TRANSFORMER=0."
    elif found is None:
        state = "not_trained_or_not_placed"
        reason = ("No trained transformer folder found locally yet. "
                  "Train in Colab, then place the output folder in the "
                  "project (see TRANSFORMER_GUIDE.md).")
    elif not all(packages.values()):
        state = "packages_missing"
        reason = ("Trained transformer folder found, but torch / "
                  "transformers are not installed in this environment.")
    else:
        state, reason = "ready", "Local transformer is ready as a second opinion."
    return {
        "available": state == "ready",
        "state": state,
        "reason": reason,
        "model_files_present": found is not None,
        "optional_packages": packages,
        "model": found["model"] if found else None,
        "parameter_count": found["parameter_count"] if found else None,
        "location": found["location"] if found else None,
        "languages": sorted(SUPPORTED_LANGUAGES),
        "role": "experimental second opinion; TF-IDF verdict stays primary",
    }


def _unavailable(status: dict, code: str, message: str) -> dict:
    return {
        "available": False,
        "state": code,
        "message": message,
        "model": status.get("model"),
        "parameter_count": status.get("parameter_count"),
        "leaning": None,
        "confidence_percent": None,
        "real_percent": None,
        "fake_percent": None,
        "note": "Transformer second opinion unavailable; TF-IDF result stands.",
    }


def _load(found: dict):
    """Lazy singleton load, local files only, no remote code."""
    key = str(found["dir"])
    with _lock:
        if _loaded.get("key") == key:
            return _loaded["tokenizer"], _loaded["model"], _loaded["torch"]
        import torch
        from transformers import (AutoModelForSequenceClassification,
                                  AutoTokenizer)
        tokenizer = AutoTokenizer.from_pretrained(
            key, local_files_only=True, trust_remote_code=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            key, local_files_only=True, trust_remote_code=False)
        model.eval()
        if torch.cuda.is_available():
            model.to("cuda")
        _loaded.update(key=key, tokenizer=tokenizer, model=model,
                       torch=torch)
        return tokenizer, model, torch


def _score_with_model(found: dict, text: str) -> tuple[float, float]:
    tokenizer, model, torch = _load(found)
    try:
        max_length = int(os.environ.get("SIGNALLENS_TRANSFORMER_MAX_LENGTH",
                                        "256"))
    except ValueError:
        max_length = 256
    max_length = min(max(max_length, 32), 512)
    inputs = tokenizer(text, truncation=True, max_length=max_length,
                       return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    probs = torch.softmax(logits, dim=-1).tolist()
    by_label = {found["labels"][str(i)]: float(p)
                for i, p in enumerate(probs)}
    return by_label["REAL"], by_label["FAKE"]


def predict_transformer(headline: str, text: str,
                        language_code: str | None = None,
                        scorer=None) -> dict:
    """Score text with the local transformer, or explain why not.

    ``scorer(found, text) -> (real_probability, fake_probability)``
    is injectable for tests so no weights are needed in CI.
    """
    status = transformer_status()
    if language_code not in SUPPORTED_LANGUAGES:
        # Punjabi script is never sent to outside services and the
        # transformer was trained for English + Urdu only.
        return _unavailable(
            status, "language_not_supported",
            "Transformer second opinion covers English and Urdu only.")
    if not status["available"] and scorer is None:
        return _unavailable(status, status["state"], status["reason"])
    found = _find_model() or {
        "dir": BASE_DIR, "location": "test", "model": "test transformer",
        "parameter_count": None, "labels": {"0": "FAKE", "1": "REAL"}}
    # Same input shape as Colab training: headline + body, with the
    # Reuters shortcut token removed.  Removed-script text is stripped.
    combined = f"{headline or ''}. {text or ''}".strip(" .")
    combined = _REMOVED_SCRIPT_RE.sub(" ", combined)
    combined = re.sub(r"\bReuters\b", "", combined)
    combined = " ".join(combined.split())[:12_000]
    if len(combined.split()) < 5:
        return _unavailable(status, "text_too_short",
                            "Text is too short for a transformer score.")
    try:
        real_p, fake_p = (scorer or _score_with_model)(found, combined)
    except Exception:
        # Never echo raw load/inference errors; TF-IDF still stands.
        return _unavailable(
            status, "inference_failed",
            "Local transformer could not run in this environment. "
            "Check optional packages and model files; TF-IDF stands.")
    total = float(real_p) + float(fake_p)
    if total <= 0:
        return _unavailable(status, "inference_failed",
                            "Local transformer returned no usable score.")
    real_p, fake_p = float(real_p) / total, float(fake_p) / total
    confidence = round(max(real_p, fake_p) * 100, 1)
    return {
        "available": True,
        "state": "scored",
        "message": "Transformer second opinion scored locally.",
        "model": found["model"],
        "parameter_count": found["parameter_count"],
        "leaning": "REAL" if real_p >= fake_p else "FAKE",
        "verdict": ("Uncertain — verify" if confidence < 65
                    else "Real-leaning" if real_p >= fake_p
                    else "Fake-leaning"),
        "confidence_percent": confidence,
        "real_percent": round(real_p * 100, 1),
        "fake_percent": round(fake_p * 100, 1),
        "note": ("Experimental second opinion from text patterns only. "
                 "Not factual proof and not evidence; TF-IDF verdict "
                 "and retrieved sources stay primary."),
    }
