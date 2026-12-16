"""YouTube extraction tests (mocked yt-dlp + caption fetch, no network)."""

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.link_extractor as le  # noqa: E402
from src.link_extractor import (  # noqa: E402
    LinkExtractionError, _caption_candidates, _youtube_error_message,
    parse_caption_srv, parse_caption_vtt)

WORDS = " ".join(f"word{i}" for i in range(60))
DESCRIPTION = " ".join(f"detail{i}" for i in range(60))


def track(ext):
    return {"ext": ext, "url": f"https://captions.example/{ext}"}


def info(**overrides):
    base = {"title": "News video", "channel": "Geo News",
            "description": DESCRIPTION, "upload_date": "20261215",
            "subtitles": {}, "automatic_captions": {}}
    base.update(overrides)
    return base


def install_fake_yt_dlp(monkeypatch, fake_info=None, error=None):
    module = types.ModuleType("yt_dlp")

    class FakeDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            if error:
                raise error
            return fake_info

    module.YoutubeDL = FakeDL
    monkeypatch.setitem(sys.modules, "yt_dlp", module)


def test_caption_vtt_and_srv_parsing():
    vtt = ("WEBVTT\n\n00:00.000 --> 00:02.000\nHello <b>world</b>\n\n"
           "00:02.000 --> 00:04.000\nthis is the news\n")
    assert parse_caption_vtt(vtt) == "Hello world this is the news"
    srv = ('<transcript><text start="0">Hello &amp; welcome</text>'
           "<text>to the news</text></transcript>")
    assert parse_caption_srv(srv) == "Hello & welcome to the news"
    srv3 = '<timedtext><body><p t="0"><s>Hello</s><s> again</s></p></body></timedtext>'
    assert parse_caption_srv(srv3) == "Hello again"


def test_translated_auto_captions_are_skipped():
    # Original speech is in a removed/unsupported language; the Urdu
    # automatic track is only a machine translation and must not be
    # checked as if it were Urdu speech.
    fake = info(automatic_captions={
        "hi-orig": [track("json3")], "ur": [track("json3")],
        "en": [track("json3")]})
    assert _caption_candidates(fake) == []
    fake = info(automatic_captions={"ur-orig": [track("vtt")]})
    candidates = _caption_candidates(fake)
    assert candidates[0]["language"] == "Urdu"
    assert candidates[0]["formats"] == [("vtt", "https://captions.example/vtt")]


def test_caption_429_falls_back_to_description(monkeypatch):
    fake = info(automatic_captions={
        "en-orig": [track("json3"), track("vtt")]})
    install_fake_yt_dlp(monkeypatch, fake)

    def blocked(url, accept=""):
        raise LinkExtractionError("The website refused the request (HTTP 429).")

    monkeypatch.setattr(le, "safe_fetch", blocked)
    result = le.extract_youtube("dQw4w9WgXcQ")
    assert result.content_type == "youtube_description"
    assert "429" in result.note
    assert result.word_count == 60


def test_json3_failure_falls_back_to_vtt(monkeypatch):
    fake = info(subtitles={"en": [track("json3"), track("vtt")]})
    install_fake_yt_dlp(monkeypatch, fake)

    def fetch(url, accept=""):
        if url.endswith("json3"):
            raise LinkExtractionError("The website refused the request (HTTP 403).")
        return "WEBVTT\n\n00:00.000 --> 00:09.000\n" + WORDS + "\n"

    monkeypatch.setattr(le, "safe_fetch", fetch)
    result = le.extract_youtube("dQw4w9WgXcQ")
    assert result.content_type == "youtube_transcript"
    assert result.word_count == 60
    assert "English transcript" in result.note


def test_no_captions_short_description_clear_error(monkeypatch):
    install_fake_yt_dlp(monkeypatch, info(description="too short"))
    with pytest.raises(LinkExtractionError) as caught:
        le.extract_youtube("dQw4w9WgXcQ")
    assert "no English, Urdu or Punjabi captions" in str(caught.value)


def test_bot_block_error_is_classified(monkeypatch):
    install_fake_yt_dlp(monkeypatch, error=Exception(
        "Sign in to confirm you're not a bot"))
    with pytest.raises(LinkExtractionError) as caught:
        le.extract_youtube("dQw4w9WgXcQ")
    assert "does not bypass" in str(caught.value)
    assert "private" in _youtube_error_message(Exception("Private video"))
    assert "age-restricted" in _youtube_error_message(
        Exception("Sign in to confirm your age. This video may be "
                  "inappropriate for some users. Age restricted"))
    assert "rate-limiting" in _youtube_error_message(
        Exception("HTTP Error 429: Too Many Requests"))
