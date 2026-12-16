"""Knowledge Sources Agent collection: background information only.

Before the CrewAI agents run, SignalLens collects context from
Wikipedia, IMF, Pakpedia, Urdu Wikipedia, HEC National Digital
Library, UrduPoint and ELIB.PK.  Wikipedia/Urdu Wikipedia use the
public MediaWiki API; the rest use the same Google/Bing News RSS
site: search as live evidence.  No login or paywall is bypassed:
HEC NDL / ELIB.PK items are public catalogue/metadata links only.

Honest classification: IMF + HEC are official/institution;
Wikipedia, Urdu Wikipedia and Pakpedia are reference/background
(not proof of breaking news alone); UrduPoint is a news outlet;
ELIB.PK is a library/catalogue.  Background items never flip the
verdict by themselves.  Any failure degrades to an honest
"unavailable" note — ML and CrewAI still run.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from src.evidence import _relevance, _search, _search_detailed, \
    _term_in_text, dedupe_sources, extract_claim

_REMOVED_SCRIPT_RE = re.compile(
    "[\u0900-\u097f\ua8e0-\ua8ff\u0a00-\u0a7f]+")
USER_AGENT = "SignalLens/1.0 (fake-news checker; knowledge sources)"
TIMEOUT = 6.0
MAX_ITEMS = 10
MAX_PER_SOURCE = 2

# Verified 2026-12-16: pakpedia.pk (Pakistan encyclopedia),
# hec.gov.pk + digitallibrary.edu.pk (HEC National Digital Library
# canonical site), elib.pk (Digital Library of Pakistan / Libmonster),
# urdupoint.com, imf.org, en/ur.wikipedia.org.
KNOWLEDGE_SOURCES = [
    {"name": "Wikipedia", "domains": ["en.wikipedia.org"],
     "source_type": "reference", "kind": "reference",
     "note": "Reference/background — not proof of breaking news alone."},
    {"name": "IMF", "domains": ["imf.org"],
     "aliases": ["imf", "international monetary fund"],
     "source_type": "official", "kind": "official",
     "note": "Official institution (International Monetary Fund)."},
    {"name": "Pakpedia", "domains": ["pakpedia.pk"],
     "aliases": ["pakpedia"],
     "source_type": "reference", "kind": "reference",
     "note": "Reference/background encyclopedia of Pakistan."},
    {"name": "Urdu Wikipedia", "domains": ["ur.wikipedia.org"],
     "source_type": "reference", "kind": "reference",
     "note": "Reference/background — not proof of breaking news alone."},
    {"name": "HEC National Digital Library",
     "domains": ["digitallibrary.edu.pk", "hec.gov.pk"],
     "aliases": ["higher education commission", "hec",
                 "national digital library"],
     "source_type": "official", "kind": "official",
     "note": ("Official institution. Public catalogue/metadata "
              "only; full texts need institutional access.")},
    {"name": "UrduPoint", "domains": ["urdupoint.com"],
     "aliases": ["urdupoint"],
     "source_type": "trusted news", "kind": "trusted news",
     "note": "News outlet."},
    {"name": "ELIB.PK", "domains": ["elib.pk"],
     "aliases": ["elib.pk", "digital library of pakistan"],
     "source_type": "library", "kind": "library",
     "note": ("Library/catalogue. Public metadata/links only; "
              "not a news source.")},
]


def _safe(value, limit=600) -> str:
    return " ".join(_REMOVED_SCRIPT_RE.sub(
        " ", str(value or "")).split())[:limit]


def _host(url: str) -> str:
    return (urllib.parse.urlparse(url or "").hostname or "").lower()


def _host_matches(url: str, domains: list[str]) -> bool:
    host = _host(url)
    return any(host == d or host.endswith("." + d) for d in domains)


def _fetch_json(url: str) -> dict:
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return json.loads(response.read(1_500_000).decode(
            "utf-8", "replace"))


def _wikipedia_items(lang: str, query: str, fetcher=None) -> list[dict]:
    """MediaWiki API search + intro extract (public, no key)."""
    params = urllib.parse.urlencode({
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": query, "gsrlimit": "3", "prop": "extracts|info",
        "exintro": "1", "explaintext": "1", "exchars": "600",
        "inprop": "url", "redirects": "1",
    })
    url = f"https://{lang}.wikipedia.org/w/api.php?{params}"
    data = (fetcher or _fetch_json)(url)
    pages = ((data.get("query") or {}).get("pages") or {})
    items = []
    for page in pages.values():
        if not isinstance(page, dict):
            continue
        title = _safe(page.get("title"), 220)
        link = str(page.get("fullurl") or "")
        if not title or not link.startswith("https://"):
            continue
        items.append({
            "title": title, "url": link[:600], "source": "",
            "published": "", "snippet": _safe(page.get("extract"), 500),
        })
    return items


def _background_relevant(item: dict, claim_info: dict) -> float | None:
    """Relaxed relevance for background: a name/number/date hit, or
    several content-word hits.  Returns score or None."""
    score = _relevance(item, claim_info)
    haystack = f"{item.get('title', '')} {item.get('snippet', '')}".lower()
    strong = (claim_info["entities"] + claim_info["numbers"]
              + claim_info.get("dates", []))
    # A Pakistan claim must not collect another country's page just
    # because it shares generic words like "International Monetary".
    if claim_info.get("pakistan_context") and "pakistan" not in haystack:
        return None
    strong_hits = sum(1 for t in strong if _term_in_text(t, haystack))
    hits = sum(1 for t in claim_info["terms"]
               if _term_in_text(t, haystack))
    if strong_hits >= 1 and hits >= 2:
        return score
    if hits >= 3:
        return score
    return None


def _source_statuses(status: str, reason: str) -> list[dict]:
    return [{
        "source": source["name"], "domains": list(source["domains"]),
        "status": status, "reason": reason, "items_found": 0,
        "source_type": source["source_type"],
    } for source in KNOWLEDGE_SOURCES]


def collect_knowledge(headline: str, text: str,
                      language_code: str = "en",
                      search_fn=None, wiki_fn=None) -> dict:
    """Collect background items.  Never raises.

    ``search_fn(query, language_code) -> (items, via)`` and
    ``wiki_fn(lang, query) -> items`` are injectable for tests.
    """
    base = {
        "status": "unavailable",
        "agent": "Knowledge Sources Agent",
        "items": [],
        "sources_checked": [s["name"] for s in KNOWLEDGE_SOURCES],
        "sources_with_results": [],
        "source_statuses": [],
        "note": ("Background information only: Wikipedia, Urdu "
                 "Wikipedia and Pakpedia are reference sources, "
                 "ELIB.PK is a library catalogue, and HEC National "
                 "Digital Library items are public metadata only. "
                 "Background alone never decides REAL or FAKE."),
        "message": "",
    }
    if language_code == "pa":
        base["status"] = "skipped"
        base["sources_checked"] = []
        base["source_statuses"] = _source_statuses(
            "skipped",
            "Skipped for Punjabi text, so Punjabi script is not "
            "sent to outside services.")
        base["message"] = ("Knowledge sources are not searched for "
                           "Punjabi text, so Punjabi script is not "
                           "sent to outside services.")
        return base
    if os.environ.get("SIGNALLENS_KNOWLEDGE", "1") == "0":
        base["status"] = "skipped"
        base["sources_checked"] = []
        base["source_statuses"] = _source_statuses(
            "skipped", "Knowledge source collection is switched off.")
        base["message"] = "Knowledge source collection is switched off."
        return base
    claim_info = extract_claim(headline, text)
    if len(claim_info["terms"]) < 3:
        base["status"] = "skipped"
        base["sources_checked"] = []
        base["source_statuses"] = _source_statuses(
            "skipped",
            "Not enough specific names or facts to collect "
            "background information.")
        base["message"] = ("Not enough specific names or facts to "
                           "collect background information.")
        return base
    # Background search works better with a short query: named
    # entities first, then key words; numbers/dates pin a breaking
    # story but hurt encyclopedia/catalogue matching.
    background_terms = []
    for term in (claim_info["entities"] + claim_info["terms"]):
        if term.isdigit() or term in claim_info.get("dates", []):
            continue
        if term.lower() not in [t.lower() for t in background_terms]:
            background_terms.append(term)
    query = " ".join(background_terms[:7])[:180].strip()
    if search_fn is None:
        def search(q, lang):
            items, via, answered = _search_detailed(
                q, language_code=lang)
            return items, via, answered
    else:
        def search(q, lang):
            result = search_fn(q, lang)
            if isinstance(result, tuple) and len(result) == 3:
                return result
            items, via = result
            # Injected search answered unless it reports no index.
            return items, via, via is not None
    wiki = wiki_fn or _wikipedia_items

    def job(source: dict) -> tuple[dict, list[dict], bool]:
        answered = True
        try:
            if source["name"] == "Wikipedia":
                raw = wiki("en", query)
            elif source["name"] == "Urdu Wikipedia":
                raw = wiki("ur", query)
            else:
                site_query = query + " (" + " OR ".join(
                    f"site:{d}" for d in source["domains"]) + ")"
                raw, _via, answered = search(site_query, language_code)
        except Exception:
            return source, [], False
        kept = []
        for item in raw or []:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "")
            if not url.startswith(("http://", "https://")):
                continue
            # Google News RSS links are redirects; the index source
            # name identifies the real publisher there.
            index_source = str(item.get("source") or "").lower()
            if not _host_matches(url, source["domains"]) and not any(
                    alias in index_source
                    for alias in source.get("aliases", [])):
                continue
            entry = {
                "title": _safe(item.get("title"), 220),
                "url": url[:600],
                "source": source["name"],
                "publisher": source["name"],
                "domain": (_host(url) if _host_matches(
                    url, source["domains"])
                    else source["domains"][0]),
                "published": _safe(item.get("published"), 40),
                "snippet": _safe(item.get("snippet"), 500),
                "extract": _safe(item.get("snippet"), 500),
                "kind": source["kind"],
                "source_type": source["source_type"],
                "classification_note": source["note"],
                "background_only": source["source_type"] not in
                {"official", "trusted news"},
            }
            if not entry["title"]:
                continue
            score = _background_relevant(entry, claim_info)
            if score is None:
                continue
            entry["relevance"] = round(score, 2)
            kept.append(entry)
        kept.sort(key=lambda e: -e["relevance"])
        return source, kept[:MAX_PER_SOURCE], answered

    try:
        with ThreadPoolExecutor(max_workers=7) as pool:
            futures = [pool.submit(job, s) for s in KNOWLEDGE_SOURCES]
            collected = []
            per_source = {}
            for source, future in zip(KNOWLEDGE_SOURCES, futures):
                try:
                    _src, kept, answered = future.result(
                        timeout=TIMEOUT * 3)
                except Exception:
                    kept, answered = [], False
                per_source[source["name"]] = (kept, answered)
                collected.extend(kept)
    except Exception:
        base["source_statuses"] = _source_statuses(
            "unavailable",
            "Knowledge source collection did not answer in time.")
        base["message"] = ("Knowledge source collection did not "
                           "answer in time; ML and CrewAI still run.")
        return base

    items = dedupe_sources(collected)[:MAX_ITEMS]
    # dedupe may reorder; keep official first, then relevance.
    rank = {"official": 0, "trusted news": 1, "reference": 2,
            "library": 3}
    items.sort(key=lambda e: (rank.get(e.get("source_type"), 4),
                              -(e.get("relevance") or 0)))
    base["items"] = items
    base["sources_with_results"] = sorted(
        {i["source"] for i in items})
    base["source_statuses"] = []
    for source in KNOWLEDGE_SOURCES:
        kept, answered = per_source.get(source["name"], ([], False))
        found = sum(1 for i in items if i["source"] == source["name"])
        if found:
            status, reason = "collected", ""
        elif answered:
            status = "searched_nothing_relevant"
            reason = ("Searched; no relevant background item was "
                      "collected from this website.")
        else:
            status = "unavailable"
            reason = "This website search did not answer."
        base["source_statuses"].append({
            "source": source["name"],
            "domains": list(source["domains"]),
            "status": status, "reason": reason,
            "items_found": found,
            "source_type": source["source_type"]})
    if items:
        base["status"] = "completed"
        base["message"] = (
            f"Background information collected from "
            f"{len(base['sources_with_results'])} knowledge "
            f"source(s): {', '.join(base['sources_with_results'])}.")
    else:
        base["status"] = "not_found"
        base["message"] = ("No relevant background information was "
                           "found in Wikipedia, IMF, Pakpedia, Urdu "
                           "Wikipedia, HEC National Digital Library, "
                           "UrduPoint or ELIB.PK for this claim.")
    return base
