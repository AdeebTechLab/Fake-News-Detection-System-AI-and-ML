"""Download the extra public datasets used by SignalLens training.

English: Hugging Face ``GonzaloA/fake_news`` (ISOT-derived, ~40.6k
articles, label 1=REAL / 0=FAKE; the dataset card states no licence, so
raw files are cached locally under ``data/raw/`` and never shipped).
Urdu: Hook and Bait Urdu (78,409 claimed items) from the authors'
GitHub repository, plus the small Hugging Face
``community-datasets/urdu_fake_news`` set kept as an external check.

Run ``python -m src.hf_data`` to download everything, or let the
training scripts call :func:`ensure_hf_data`.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
HF_DIR = BASE_DIR / "data" / "raw" / "hf"
HOOK_BAIT_DIR = BASE_DIR / "data" / "raw" / "hook_bait"

HF_FILES = {
    "gonzalo_train.csv":
        "https://huggingface.co/datasets/GonzaloA/fake_news/resolve/main/train.csv",
    "gonzalo_validation.csv":
        "https://huggingface.co/datasets/GonzaloA/fake_news/resolve/main/evaluation.csv",
    "gonzalo_test.csv":
        "https://huggingface.co/datasets/GonzaloA/fake_news/resolve/main/test.csv",
    "urdu_fake_train.parquet":
        "https://huggingface.co/datasets/community-datasets/urdu_fake_news/resolve/main/data/train-00000-of-00001.parquet",
    "urdu_fake_test.parquet":
        "https://huggingface.co/datasets/community-datasets/urdu_fake_news/resolve/main/data/test-00000-of-00001.parquet",
}
HOOK_BAIT_API = "https://api.github.com/repos/Sheetal83/Hook-and-Bait-Urdu/contents"


def _download(url: str, destination: Path) -> Path:
    if destination.exists() and destination.stat().st_size > 1000:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {destination.name} ...")
    request = urllib.request.Request(url, headers={"User-Agent": "SignalLens-training"})
    with urllib.request.urlopen(request, timeout=300) as response:
        destination.write_bytes(response.read())
    print(f"  saved {destination} ({destination.stat().st_size / 1e6:.1f} MB)")
    return destination


def ensure_hf_data() -> dict[str, Path]:
    """Download (once) and return paths of the extra dataset files."""
    paths = {name: _download(url, HF_DIR / name) for name, url in HF_FILES.items()}
    request = urllib.request.Request(
        HOOK_BAIT_API, headers={"User-Agent": "SignalLens-training"})
    with urllib.request.urlopen(request, timeout=60) as response:
        listing = json.load(response)
    for item in listing:
        if item["name"].endswith(".xlsx"):
            paths[item["name"]] = _download(
                item["download_url"], HOOK_BAIT_DIR / item["name"])
    return paths


if __name__ == "__main__":
    for name, path in ensure_hf_data().items():
        print(name, path, path.stat().st_size)
