"""Collect recent labelled English news for the current-news update.

Two public sources, used in a way that keeps labels honest:

* **REAL** — recent articles from established Pakistani English outlets
  (Dawn, Geo News, ARY News, Express Tribune, Business Recorder,
  Daily Times) plus BBC News, read from their public RSS feeds.  Where
  a feed carries only a summary (Geo/ARY/BBC), the article page itself
  is fetched and the readable text extracted with the same parser the
  link checker uses.
* **FAKE** — the *claim text* from Soch Fact Check (a Pakistani
  fact-checking outlet).  Each of its articles states the viral claim
  and then the fact; only the claim is kept and labelled FAKE.  The
  debunking prose is never labelled fake, because that would teach the
  model that fact-check writing is fake news.

Raw article text is cached under ``data/raw/`` (git-ignored, excluded
from release ZIPs — it is the outlets' copyrighted text).  A provenance
file with source, date, title and URL for every item (no article body)
is written to ``data/current_data_provenance.json`` so the training set
behind the shipped model can be audited.

Re-running training reuses the cache; pass ``--refresh-current`` to
collect a fresh snapshot from the live feeds.
"""

from __future__ import annotations

import html
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .link_extractor import parse_article_html, safe_fetch

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_PATH = BASE_DIR / "data" / "raw" / "current_news_cache.json"
PROVENANCE_PATH = BASE_DIR / "data" / "current_data_provenance.json"

USER_AGENT = "Mozilla/5.0 SignalLens research (student project)"
CONTENT_TAG = "{http://purl.org/rss/1.0/modules/content/}encoded"

RSS_FEEDS: list[tuple[str, str]] = (
    [("Dawn", f"https://www.dawn.com/feeds/{s}")
     for s in ("home", "pakistan", "world", "business", "sport")]
    + [("Express Tribune", f"https://tribune.com.pk/feed/{s}")
       for s in ("home", "pakistan", "world", "business", "sports",
                 "technology", "life-style")]
    + [("Business Recorder", f"https://www.brecorder.com/feeds/{s}")
       for s in ("latest-news", "pakistan", "business", "world")]
    + [("Geo News", f"https://www.geo.tv/rss/1/{i}") for i in range(8)]
    + [
        ("ARY News", "https://arynews.tv/feed/"),
        ("BBC News", "https://feeds.bbci.co.uk/news/rss.xml"),
        ("BBC News", "https://feeds.bbci.co.uk/news/world/asia/rss.xml"),
        ("Daily Times", "https://dailytimes.com.pk/feed/"),
    ]
)
# Feeds whose RSS body is only a summary: fetch the article page.
FULL_TEXT_CAPS = {"Geo News": 90, "ARY News": 80, "BBC News": 35,
                  "Daily Times": 10}
SOCH_API = ("https://sochfactcheck.com/wp-json/wp/v2/posts"
            "?per_page=100&page={page}&_fields=date,link,title,content")
SOCH_PAGES = 15
MIN_REAL_WORDS = 60


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=25) as response:
        return response.read()


def _strip_html(text: str) -> str:
    text = re.sub(r"<script.*?</script>", " ", text or "", flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def collect_real_articles() -> list[dict]:
    items: dict[str, dict] = {}
    for source, feed_url in RSS_FEEDS:
        try:
            root = ET.fromstring(_get(feed_url))
        except Exception as exc:  # one dead feed must not kill training
            print(f"  feed skipped ({source}): {exc}")
            continue
        for item in root.findall(".//item"):
            link = (item.findtext("link") or "").strip()
            title = _strip_html(item.findtext("title") or "")
            body = _strip_html(item.findtext(CONTENT_TAG)
                               or item.findtext("description") or "")
            if link and title and link not in items:
                items[link] = {
                    "source": source, "url": link, "title": title,
                    "text": body,
                    "date": (item.findtext("pubDate") or "").strip(),
                    "label": "REAL",
                }

    todo, counts = [], Counter()
    for record in items.values():
        if len(record["text"].split()) >= 80:
            continue
        if counts[record["source"]] >= FULL_TEXT_CAPS.get(record["source"], 0):
            continue
        counts[record["source"]] += 1
        todo.append(record)

    def fetch_one(record: dict) -> None:
        try:
            _, body = parse_article_html(safe_fetch(record["url"]))
            if len(body.split()) >= MIN_REAL_WORDS:
                record["text"] = body
        except Exception:
            pass  # keep the RSS summary; the word filter drops it later

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(fetch_one, todo))

    usable, seen_titles = [], set()
    for record in items.values():
        if len(record["text"].split()) < MIN_REAL_WORDS:
            continue
        key = record["title"].lower()[:120]
        if key in seen_titles:
            continue
        seen_titles.add(key)
        usable.append(record)
    return usable


def collect_fake_claims() -> list[dict]:
    claims: list[dict] = []
    for page in range(1, SOCH_PAGES + 1):
        try:
            posts = json.loads(_get(SOCH_API.format(page=page)))
        except Exception as exc:
            print(f"  Soch page {page} skipped: {exc}")
            break
        if not posts:
            break
        for post in posts:
            content = _strip_html(post["content"]["rendered"])
            match = re.search(r"Claim:\s*(.+?)\s*Fact\s*:", content)
            if not match:
                continue
            claim = re.sub(r"^Author:.*?Claim:\s*", "", match.group(1).strip())
            if len(claim.split()) < 5:
                continue
            claims.append({
                "source": "Soch Fact Check",
                "url": post["link"],
                "title": _strip_html(post["title"]["rendered"]),
                "text": claim,
                "date": post["date"],
                "label": "FAKE",
            })
    usable, seen = [], set()
    for record in claims:  # API returns newest first; keep that order
        key = record["text"].lower()[:150]
        if key in seen:
            continue
        seen.add(key)
        usable.append(record)
    return usable


def collect_current_data(refresh: bool = False) -> tuple[list[dict], list[dict]]:
    """Return (real_articles, fake_claims), using the on-disk cache."""
    if CACHE_PATH.exists() and not refresh:
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        print(f"Current-news cache: {len(cached['real'])} real articles, "
              f"{len(cached['fake_claims'])} fake claims "
              f"(collected {cached.get('collected_at_utc', 'unknown')})")
        return cached["real"], cached["fake_claims"]

    print("Collecting recent real articles from outlet RSS feeds…")
    real = collect_real_articles()
    print(f"  {len(real)} usable real articles: "
          f"{dict(Counter(r['source'] for r in real))}")
    print("Collecting verified-false claims from Soch Fact Check…")
    fake_claims = collect_fake_claims()
    print(f"  {len(fake_claims)} usable fake claims")

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    collected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    CACHE_PATH.write_text(json.dumps(
        {"collected_at_utc": collected_at, "real": real,
         "fake_claims": fake_claims}), encoding="utf-8")
    write_provenance(real, fake_claims, collected_at)
    return real, fake_claims


def write_provenance(real: list[dict], fake_claims: list[dict],
                     collected_at: str) -> None:
    """Audit trail: where every current-news training item came from.

    Titles/URLs/dates only — no article body text is redistributed.
    """
    PROVENANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    provenance = {
        "collected_at_utc": collected_at,
        "method": (
            "REAL: recent articles from established outlets' public RSS "
            "feeds (article page fetched where the feed has only a "
            "summary). FAKE: claim text only from Soch Fact Check "
            "articles, which verify each claim as false/misleading; "
            "debunk prose is excluded. Raw text is cached locally under "
            "data/raw/ and is not redistributed."
        ),
        "counts": {
            "real_articles": len(real),
            "real_by_source": dict(Counter(r["source"] for r in real)),
            "fake_claims": len(fake_claims),
        },
        "items": [
            {key: record[key] for key in ("label", "source", "date",
                                           "title", "url")}
            for record in real + fake_claims
        ],
    }
    PROVENANCE_PATH.write_text(json.dumps(provenance, indent=2),
                               encoding="utf-8")
