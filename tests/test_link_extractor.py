"""Link-extraction tests (no network: parsers and validation only)."""

import sys
import urllib.parse
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.link_extractor import (  # noqa: E402
    LinkExtractionError,
    extract_from_url,
    parse_article_html,
    parse_caption_json3,
    parse_x_oembed,
    parse_x_status,
    parse_youtube_id,
)


def parsed(url):
    return urllib.parse.urlparse(url)


def test_youtube_id_formats():
    assert parse_youtube_id(parsed("https://www.youtube.com/watch?v=dQw4w9WgXcQ")) == "dQw4w9WgXcQ"
    assert parse_youtube_id(parsed("https://youtu.be/dQw4w9WgXcQ?t=10")) == "dQw4w9WgXcQ"
    assert parse_youtube_id(parsed("https://www.youtube.com/shorts/dQw4w9WgXcQ")) == "dQw4w9WgXcQ"
    assert parse_youtube_id(parsed("https://www.youtube.com/@somechannel")) is None
    assert parse_youtube_id(parsed("https://example.com/watch?v=dQw4w9WgXcQ")) is None


def test_x_status_parsing():
    assert parse_x_status(parsed("https://x.com/BBCBreaking/status/123456")) == ("BBCBreaking", "123456")
    assert parse_x_status(parsed("https://twitter.com/jack/status/20")) == ("jack", "20")
    assert parse_x_status(parsed("https://x.com/BBCBreaking")) is None


def test_caption_json3_parsing():
    payload = (
        '{"events":[{"segs":[{"utf8":"[Music] Hello "},{"utf8":"world"}]},'
        '{"segs":[{"utf8":"this is the news"}]}]}'
    )
    assert parse_caption_json3(payload) == "Hello world this is the news"
    assert parse_caption_json3("not json") == ""


def test_x_oembed_parsing():
    import json

    payload = json.dumps(
        {
            "author_name": "BBC Breaking",
            "html": (
                '<blockquote><p lang="en">Big news &amp; updates '
                "https://t.co/abc</p>&mdash; BBC (@BBCBreaking)</blockquote>"
            ),
        }
    )
    author, text = parse_x_oembed(payload)
    assert author == "BBC Breaking"
    assert text == "Big news & updates"


def test_article_html_parsing():
    page = """
    <html><head>
      <meta property="og:title" content="City approves new budget">
      <title>Ignored title</title>
    </head><body>
      <nav><p>Navigation text that is long enough to be a paragraph here.</p></nav>
      <article>
        <p>The city council voted on Monday to approve the annual budget after a long debate.</p>
        <p>Officials said the new budget includes funding for schools, roads and hospitals.</p>
      </article>
      <footer><p>Footer text that is long enough to be a paragraph here too.</p></footer>
    </body></html>
    """
    title, text = parse_article_html(page)
    assert title == "City approves new budget"
    assert "city council voted" in text
    assert "Navigation text" not in text
    assert "Footer text" not in text


def test_private_and_invalid_links_rejected():
    with pytest.raises(LinkExtractionError):
        extract_from_url("http://localhost:5000/admin")
    with pytest.raises(LinkExtractionError):
        extract_from_url("http://127.0.0.1/secret")
    with pytest.raises(LinkExtractionError):
        extract_from_url("ftp://example.com/file")
    with pytest.raises(LinkExtractionError):
        extract_from_url("")
    with pytest.raises(LinkExtractionError):
        extract_from_url("https://www.youtube.com/@somechannel")
