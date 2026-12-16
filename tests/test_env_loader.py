"""Tests for safe .env loading (no real secrets anywhere here)."""

import os

from src.env_loader import load_project_env, parse_env_text


def test_parse_basic_quotes_comments_and_export():
    values = parse_env_text(
        "# comment\n"
        "\n"
        "GEMINI_API_KEY=fake-test-key-1234567890\n"
        "export MONGODB_URI='mongodb+srv://u:p@cluster.example.net/db?x=1'\n"
        'MONGODB_DATABASE = "signallens_db"  \n'
        "EMPTY=\n"
        "not a valid line\n"
        "9BAD=nope\n"
    )
    assert values["GEMINI_API_KEY"] == "fake-test-key-1234567890"
    assert values["MONGODB_URI"].startswith("mongodb+srv://")
    assert values["MONGODB_DATABASE"] == "signallens_db"
    assert "EMPTY" not in values
    assert "9BAD" not in values


def test_load_project_env_sets_missing_only(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "GEMINI_API_KEY=from-dotenv-file-123456\n"
        "MONGODB_URI=mongodb://127.0.0.1:27017\n"
        "MONGODB_DATABASE=signallens_db\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("MONGODB_DATABASE", raising=False)
    # A value already set in PowerShell / hosting must win over .env.
    monkeypatch.setenv("MONGODB_URI", "mongodb://already-set.example.net")

    loaded = load_project_env(tmp_path)

    assert os.environ["GEMINI_API_KEY"] == "from-dotenv-file-123456"
    assert os.environ["MONGODB_URI"] == "mongodb://already-set.example.net"
    assert os.environ["MONGODB_DATABASE"] == "signallens_db"
    assert "GEMINI_API_KEY" in loaded
    assert "MONGODB_URI" not in loaded


def test_missing_or_malformed_env_never_raises(tmp_path):
    assert load_project_env(tmp_path) == ()
    (tmp_path / ".env").write_bytes(b"\xff\xfe not really an env file")
    assert load_project_env(tmp_path) == ()


def test_env_txt_is_not_loaded(tmp_path, monkeypatch):
    # Windows sometimes saves ".env.txt"; that is a different file and
    # must be renamed to exactly ".env" (guides say so).
    (tmp_path / ".env.txt").write_text(
        "GEMINI_API_KEY=should-not-load-123456\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert load_project_env(tmp_path) == ()
    assert "GEMINI_API_KEY" not in os.environ


def test_example_placeholders_count_as_missing(monkeypatch):
    from src.database import SignalLensDatabase
    from src.deep_check import deep_check_status

    monkeypatch.setenv("GEMINI_API_KEY", "your_private_key_here")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert deep_check_status()["gemini_key_set"] is False

    db = SignalLensDatabase(
        uri="mongodb+srv://<username>:<password>@<cluster>.mongodb.net/")
    assert db.configured is False
