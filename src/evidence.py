"""Live evidence search, kept separate from the ML verdict.

The TF-IDF model judges writing style.  This module does the other job
a careful reader does: it takes the claim's key terms and searches
live news indexes (Google News RSS, with Bing News RSS as fallback —
neither needs an API key) for

* the same story on official government/institution websites
  (preferred first when relevant),
* the same story on established outlets (Dawn, Geo, ARY, Express
  Tribune, BBC, Reuters, AP, ...) from different websites, and
* a fact-check of the same claim (Soch, AFP, Geo, Reuters, AP).

Copied/syndicated reports with near-identical headlines are
deduplicated and counted once, so one wire story on five websites
never looks like five independent confirmations.

The result is reported as its own "evidence" verdict next to the ML
verdict.  It never changes the model's probabilities and it is never
presented as proof: a story can be widely reported and still wrong,
and a true story may not be indexed yet.  No evidence system can
promise 100% — this one says plainly what it found, or that it found
nothing.

Safety: queries are built only from sanitised key terms (length
capped, no URLs, no removed-script text), requests go only to the two
fixed search hosts with short timeouts, responses are size-capped,
and only http/https result links are shown.  Any failure degrades to
"search unavailable" — the ML result still stands.
"""

from __future__ import annotations

import html
import os
import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from src.source_trust import TRUSTED_OUTLETS

# ----------------------------------------------------------------------
# Source lists.  Matched on result domain when known, else on the
# source name the index reports.  Small hand-kept lists, like
# src.source_trust — absence means unknown, not fake.

FACT_CHECKERS = {
    "sochfactcheck.com": "Soch Fact Check",
    "factcheck.afp.com": "AFP Fact Check",
    "geo.tv": "Geo Fact Check",          # Geo runs its fact-check desk on geo.tv
    "reuters.com": "Reuters Fact Check",
    "apnews.com": "AP Fact Check",
}


# Official government / institution sources, preferred first when a
# claim touches their subject.  Any *.gov.pk host also counts as
# official (see _official_name); this list names the well-known ones
# so the publisher shown to the user is readable, not a bare domain.
OFFICIAL_SOURCES = {
    "pid.gov.pk": "Press Information Department",
    "pmo.gov.pk": "Prime Minister's Office",
    "mofa.gov.pk": "Ministry of Foreign Affairs",
    "finance.gov.pk": "Ministry of Finance",
    "moib.gov.pk": "Ministry of Information and Broadcasting",
    "interior.gov.pk": "Ministry of Interior",
    "nhsrc.gov.pk": "Ministry of National Health Services",
    "mofept.gov.pk": "Ministry of Education",
    "climate.gov.pk": "Ministry of Climate Change",
    "sbp.org.pk": "State Bank of Pakistan",
    "ecp.gov.pk": "Election Commission of Pakistan",
    "pmd.gov.pk": "Pakistan Meteorological Department",
    "ndma.gov.pk": "National Disaster Management Authority",
    "nha.gov.pk": "National Highway Authority",
    "hec.gov.pk": "Higher Education Commission",
    "pbs.gov.pk": "Pakistan Bureau of Statistics",
    "fbr.gov.pk": "Federal Board of Revenue",
    "nadra.gov.pk": "NADRA",
    "app.com.pk": "Associated Press of Pakistan",
    "radio.gov.pk": "Radio Pakistan",
    "ptv.com.pk": "Pakistan Television",
    "pakistan.gov.pk": "Government of Pakistan",
    "punjab.gov.pk": "Government of Punjab",
    "bikes.punjab.gov.pk": "CM Punjab E-Bike Scheme",
    "pitb.gov.pk": "Punjab Information Technology Board",
    "sindh.gov.pk": "Government of Sindh",
    "kp.gov.pk": "Government of Khyber Pakhtunkhwa",
    "balochistan.gov.pk": "Government of Balochistan",
    "ajk.gov.pk": "Government of Azad Jammu and Kashmir",
    "gb.gov.pk": "Government of Gilgit-Baltistan",
    "na.gov.pk": "National Assembly of Pakistan",
    "senate.gov.pk": "Senate of Pakistan",
    "supremecourt.gov.pk": "Supreme Court of Pakistan",
    "ispr.gov.pk": "Inter Services Public Relations",
    "pta.gov.pk": "Pakistan Telecommunication Authority",
    "pemra.gov.pk": "Pakistan Electronic Media Regulatory Authority",
    "ogra.org.pk": "Oil and Gas Regulatory Authority",
    "nepra.org.pk": "National Electric Power Regulatory Authority",
    "secp.gov.pk": "Securities and Exchange Commission of Pakistan",
    "who.int": "World Health Organization",
    "un.org": "United Nations",
    "worldbank.org": "World Bank",
    "imf.org": "International Monetary Fund",
    "nasa.gov": "NASA",
}

# Source-type preference: official first, then fact-checkers (they
# judge the claim directly), then trusted news outlets.
SOURCE_TYPE_PRIORITY = {"official": 0, "fact-check": 1, "trusted news": 2}
SOURCE_TYPE_LABELS = {
    "official": "Official source",
    "fact-check": "Fact-checker",
    "trusted news": "Trusted news outlet",
}

# Extra site: filters used only for the fact-check query (paths are not
# allowed in site: filters everywhere, so domains carry the search and
# the relevance/false-wording checks do the rest).
_FACTCHECK_SITES = ["sochfactcheck.com", "factcheck.afp.com", "geo.tv",
                    "reuters.com", "apnews.com"]

# site: filters for the official-source query.  ``site:gov.pk``
# covers Pakistan government hosts generally; named institutions
# outside .gov.pk are listed individually.
_OFFICIAL_SITES = ["gov.pk", "sbp.org.pk", "app.com.pk", "ptv.com.pk",
                   "ogra.org.pk", "nepra.org.pk", "secp.gov.pk",
                   "who.int", "un.org", "worldbank.org", "imf.org",
                   "nasa.gov"]

# Names as the indexes report them -> canonical outlet name.
_SOURCE_NAME_ALIASES = {
    "dawn": "Dawn", "dawn epaper": "Dawn",
    "geo news": "Geo News", "geo tv": "Geo News", "geo.tv": "Geo News",
    "ary news": "ARY News", "arynews.tv": "ARY News",
    "the express tribune": "Express Tribune",
    "express tribune": "Express Tribune", "tribune.com.pk": "Express Tribune",
    "business recorder": "Business Recorder", "brecorder.com": "Business Recorder",
    "the news international": "The News International",
    "daily times": "Daily Times", "the nation": "The Nation",
    "samaa tv": "Samaa TV", "samaa": "Samaa TV",
    "pakistan today": "Pakistan Today", "hum news": "Hum News",
    "aaj news": "Aaj News", "dunya news": "Dunya News",
    "daily dunya": "Daily Dunya", "express news": "Express News",
    "daily jang": "Daily Jang", "jang": "Daily Jang",
    "nawa-i-waqt": "Nawa-i-Waqt", "nawaiwaqt": "Nawa-i-Waqt",
    "bol news": "BOL News", "dawn news": "Dawn News",
    "pakistan observer": "Pakistan Observer",
    "daily pakistan": "Daily Pakistan",
    "bbc news": "BBC News", "bbc": "BBC News",
    "reuters": "Reuters", "associated press": "Associated Press",
    "ap news": "Associated Press", "al jazeera": "Al Jazeera",
    "soch fact check": "Soch Fact Check", "sochfactcheck": "Soch Fact Check",
    "afp fact check": "AFP Fact Check",
    "associated press of pakistan": "Associated Press of Pakistan",
    "app": "Associated Press of Pakistan",
    "press information department": "Press Information Department",
    "state bank of pakistan": "State Bank of Pakistan",
    "radio pakistan": "Radio Pakistan",
}

_FACTCHECK_NAMES = {"Soch Fact Check", "AFP Fact Check"}

# Wording that marks a fact-check as debunking the claim.
_DEBUNK_RE = re.compile(
    r"\b(false|fake|misleading|fabricated|doctored|ai[- ]generated|"
    r"no evidence|not true|untrue|debunk\w*|hoax|old (video|photo|image)|"
    r"out of context|did not|does not show|no,|claim is false|"
    r"fact check:?\s*(false|misleading))\b",
    re.IGNORECASE,
)

_STOPWORDS = set("""
the a an and or but if then else of at by for with about into through
after over between out against during without before under around among
is are was were be been being have has had do does did will would shall
should can could may might must this that these those i you he she it we
they them his her its our their my your me him us as on in to from up
down not no yes so too very just also more most other some such only own
same than s t don now said says say according new news report reports
""".split())

# Removed-script ranges (same guard as app.py): never send or echo them.
_REMOVED_SCRIPT_RE = re.compile("[\u0900-\u097f\ua8e0-\ua8ff\u0a00-\u0a7f]+")
_WORD_RE = re.compile(r"[^\W\d_][\w'-]*|\d[\d,.]*%?", re.UNICODE)
_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+(?:of|the|and)\s+|\s+)){1,3}[A-Z][a-z]+\b|\b[A-Z][a-z]{2,}\b")
_NUMBER_RE = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|\b\d+(?:\.\d+)?%?")
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}\s+)?(?:January|February|March|April|May|June|July|"
    r"August|September|October|November|December)\s+\d{4}\b|"
    r"\b\d{4}-\d{2}-\d{2}\b", re.IGNORECASE)
_PAKISTANI_ENTITIES = (
    "Maryam Nawaz", "Shehbaz Sharif", "Nawaz Sharif", "Imran Khan",
    "Bilawal Bhutto", "Asif Ali Zardari", "CM Punjab", "Punjab",
    "Sindh", "Khyber Pakhtunkhwa", "Balochistan", "Gilgit-Baltistan",
    "Azad Kashmir", "Islamabad", "Karachi", "Lahore", "Rawalpindi",
    "Peshawar", "Quetta", "Multan", "Faisalabad", "State Bank",
    "Election Commission", "Supreme Court", "National Assembly",
    "Pakistan Army", "E-Bike Scheme", "Benazir Income Support",
)
_PAKISTAN_CONTEXT_RE = re.compile(
    r"\b(pakistan|pakistani|punjab|sindh|balochistan|khyber|"
    r"islamabad|karachi|lahore|rawalpindi|peshawar|quetta|multan|"
    r"faisalabad|gov\.pk|pkr|rs\.?\s*\d)", re.IGNORECASE)

MAX_QUERY_TERMS = 10
MAX_QUERY_CHARS = 180
SEARCH_TIMEOUT = 6.0
MAX_RESPONSE_BYTES = 1_500_000
CACHE_TTL_SECONDS = 600
CACHE_MAX_ENTRIES = 64
USER_AGENT = "SignalLens/1.0 (fake-news checker; evidence search)"

_cache: dict[str, tuple[float, dict]] = {}
_cache_lock = threading.Lock()


def evidence_enabled() -> bool:
    return os.environ.get("SIGNALLENS_EVIDENCE", "1") != "0"


def _screen_safe(value: str) -> str:
    return " ".join(_REMOVED_SCRIPT_RE.sub(" ", value or "").split())


# ----------------------------------------------------------------------
# Claim / key-term extraction
def extract_claim(headline: str, body: str) -> dict:
    """Pull a short claim plus searchable key terms from the input.

    Headline wins; otherwise the first sentence of the body.  Key terms
    favour named entities and numbers (they pin a story down), then the
    most frequent content words.  Generic words alone never drive a
    match — relevance scoring requires several of these terms.
    """
    headline = _screen_safe(headline)
    body = _screen_safe(body)
    claim = headline
    if not claim and body:
        first = re.split(r"(?<=[.!?؟۔])\s+", body, maxsplit=1)[0]
        claim = first[:240].strip()
    source = f"{headline}. {body[:4000]}".strip()

    # Multi-word names only: single capitalised words are too often
    # sentence starts, weekdays, or headline title-case, and would let
    # generic stories match on "Tuesday".
    entities: list[str] = []
    # Known Pakistani people/places/institutions first: they pin a
    # local story down better than generic capitalised phrases such
    # as "Bike Scheme Phase".
    for name in _PAKISTANI_ENTITIES:
        if re.search(r"\b" + re.escape(name) + r"\b", source,
                     re.IGNORECASE) and name not in entities:
            entities.append(name)
    for match in _ENTITY_RE.findall(source):
        name = " ".join(match.split()).strip()
        if " " in name and name.lower() not in _STOPWORDS:
            if name not in entities and not any(
                    name.lower() in known.lower()
                    or known.lower() in name.lower()
                    for known in entities):
                entities.append(name)
    numbers = []
    for num in _NUMBER_RE.findall(source):
        if num not in numbers and len(num) >= 2:
            numbers.append(num)
    dates = []
    for date in _DATE_RE.findall(source):
        clean_date = " ".join(date.split())
        if clean_date not in dates:
            dates.append(clean_date)

    words = [w.lower() for w in _WORD_RE.findall(source)]
    content = [w for w in words if len(w) > 2 and w not in _STOPWORDS
               and not w.isdigit()]
    frequent = [w for w, _ in Counter(content).most_common(24)]

    terms: list[str] = []
    for term in entities[:4] + numbers[:2] + dates[:1] + frequent:
        low = term.lower()
        if low not in [t.lower() for t in terms]:
            terms.append(term)
        if len(terms) >= MAX_QUERY_TERMS:
            break
    return {"claim": claim[:240], "terms": terms,
            "entities": entities[:4], "numbers": numbers[:2],
            "dates": dates[:2],
            "pakistan_context": bool(
                _PAKISTAN_CONTEXT_RE.search(source))}


def _query_terms_text(terms: list[str]) -> str:
    text = " ".join(terms)
    return text[:MAX_QUERY_CHARS].strip()


# ----------------------------------------------------------------------
# Search fetching (fixed hosts only; injectable for tests)
def _fetch_rss(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=SEARCH_TIMEOUT) as response:
        return response.read(MAX_RESPONSE_BYTES + 1)[:MAX_RESPONSE_BYTES]


def _google_url(query: str, language_code: str = "en") -> str:
    locale = "ur" if language_code == "ur" else "en"
    return ("https://news.google.com/rss/search?q="
            + urllib.parse.quote(query)
            + f"&hl={locale}-PK&gl=PK&ceid=PK:{locale}")


def _bing_url(query: str, language_code: str = "en") -> str:
    locale = "ur" if language_code == "ur" else "en"
    return ("https://www.bing.com/news/search?q="
            + urllib.parse.quote(query)
            + f"&format=rss&cc=PK&setlang={locale}")


def _strip_html(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", value or "")
    return " ".join(html.unescape(text).split())


def _unwrap_bing_link(link: str) -> str:
    parsed = urllib.parse.urlparse(link)
    if "bing.com" in (parsed.hostname or ""):
        target = urllib.parse.parse_qs(parsed.query).get("url", [""])[0]
        if target.startswith(("http://", "https://")):
            return target
    return link


def parse_rss(data: bytes) -> list[dict]:
    """Parse Google/Bing News RSS into plain result dicts."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return []
    results = []
    for item in root.iter("item"):
        fields = {}
        for child in item:
            tag = child.tag.rsplit("}", 1)[-1].lower()
            fields[tag] = (child.text or "").strip()
        title = _screen_safe(_strip_html(fields.get("title", "")))
        link = _unwrap_bing_link(fields.get("link", "").strip())
        if not title or not link.startswith(("http://", "https://")):
            continue
        source = _screen_safe(fields.get("source", ""))
        # Google appends " - Outlet" to titles; drop it when it matches.
        if source and title.lower().endswith(" - " + source.lower()):
            title = title[: -(len(source) + 3)].strip()
        snippet = _screen_safe(_strip_html(fields.get("description", "")))[:320]
        if snippet.lower().startswith(title.lower()[:60]):
            snippet = ""  # Google descriptions often just repeat the title
        results.append({
            "title": title[:220],
            "url": link[:600],
            "source": source[:80],
            "published": fields.get("pubdate", "")[:40],
            "snippet": snippet,
        })
    return results


def _search_detailed(query: str, fetcher=_fetch_rss,
                     language_code: str = "en") -> tuple[list[dict], str | None, bool]:
    """Google News RSS first, Bing News RSS as fallback.

    Returns ``(items, via, answered)``.  ``answered`` is True when a
    search index actually responded, even with zero results, so the
    collection log can honestly separate "searched, nothing
    relevant" from "search unavailable".
    """
    answered = False
    for name, build in (("Google News", _google_url), ("Bing News", _bing_url)):
        try:
            items = parse_rss(fetcher(build(query, language_code)))
            answered = True
            if items:
                return items, name, True
        except Exception:  # network, HTTP, parse — degrade, never crash
            continue
    return [], None, answered


def _search(query: str, fetcher=_fetch_rss,
            language_code: str = "en") -> tuple[list[dict], str | None]:
    items, via, _answered = _search_detailed(query, fetcher, language_code)
    return items, via


# ----------------------------------------------------------------------
# Relevance + classification
_DEDICATED_FACTCHECK_DOMAINS = {"sochfactcheck.com", "factcheck.afp.com"}
_FACTCHECK_SIGNAL_RE = re.compile(
    r"fact[- ]?check|factcheck|debunk|misleading|false claim|"
    r"claim is false|ai[- ]generated|no evidence", re.IGNORECASE)


def _canonical_source(item: dict) -> str | None:
    host = (urllib.parse.urlparse(item["url"]).hostname or "").lower()
    for domain, name in sorted(TRUSTED_OUTLETS.items(),
                               key=lambda item: -len(item[0])):
        if host == domain or host.endswith("." + domain):
            return name
    for domain, name in sorted(FACT_CHECKERS.items(),
                               key=lambda item: -len(item[0])):
        if host == domain or host.endswith("." + domain):
            return name
    return _SOURCE_NAME_ALIASES.get(item["source"].strip().lower())


def _factcheck_name(item: dict, canonical: str | None) -> str | None:
    """Name the fact-check desk only when the item really is one.

    Soch/AFP live on dedicated domains.  Geo/Reuters/AP host their
    fact-check desks beside ordinary news, so those items must show a
    fact-check signal in the URL or wording — domain alone would label
    every Geo news story a fact-check.
    """
    host = (urllib.parse.urlparse(item["url"]).hostname or "").lower()
    if any(host == d or host.endswith("." + d)
           for d in _DEDICATED_FACTCHECK_DOMAINS):
        return canonical if canonical in _FACTCHECK_NAMES else "Fact Check"
    if canonical in _FACTCHECK_NAMES:
        return canonical
    signal = bool(_FACTCHECK_SIGNAL_RE.search(
        f"{item['url']} {item['title']} {item['snippet']}"))
    if not signal:
        return None
    return {"Geo News": "Geo Fact Check",
            "Reuters": "Reuters Fact Check",
            "Associated Press": "AP Fact Check"}.get(canonical or "")


def _term_in_text(term: str, haystack: str) -> bool:
    term = term.lower()
    if term in haystack:
        return True
    # Numbers are written both ways in Pakistani reporting:
    # 100,000 in a claim and 100000 in a headline are the same fact.
    compact_term = term.replace(",", "")
    compact_haystack = haystack.replace(",", "")
    if compact_term != term and compact_term in compact_haystack:
        return True
    # Headlines often shorten a long name ("Chief Minister Maryam
    # Nawaz" -> "Maryam Nawaz").  Count a multi-word term when most
    # of its meaningful words are present, never on one generic word.
    tokens = [t for t in re.findall(r"[a-z0-9]+", term)
              if len(t) > 2]
    if len(tokens) >= 3:
        present = sum(1 for token in tokens
                      if re.search(r"\b" + re.escape(token) + r"\b",
                                   haystack))
        return present >= 2 and present / len(tokens) >= 0.6
    return False


def _relevance(item: dict, claim_info: dict) -> float:
    """0..1 overlap between claim terms and the result title/snippet."""
    haystack = f"{item['title']} {item['snippet']}".lower()
    terms = claim_info["terms"]
    if not terms:
        return 0.0
    matched = 0.0
    strong = (claim_info["entities"] + claim_info["numbers"]
              + claim_info.get("dates", []))
    for term in terms:
        if _term_in_text(term, haystack):
            matched += 1.5 if term in strong else 1.0
    score = matched / max(len(terms), 1)
    claim = claim_info["claim"].lower()
    if len(claim) > 25 and claim[:60] in haystack:
        score += 0.25
    return min(score, 1.0)


def _is_meaningful(item: dict, claim_info: dict, score: float) -> bool:
    """Guard against generic-word false matches."""
    haystack = f"{item['title']} {item['snippet']}".lower()
    hits = sum(1 for t in claim_info["terms"]
               if _term_in_text(t, haystack))
    entity_hits = sum(1 for e in claim_info["entities"]
                      if _term_in_text(e, haystack))
    number_hits = sum(1 for n in claim_info["numbers"]
                      if _term_in_text(n, haystack))
    date_hits = sum(1 for d in claim_info.get("dates", [])
                    if _term_in_text(d, haystack))
    if claim_info["entities"] or claim_info["numbers"]:
        # A story is pinned down by its names/numbers/dates; generic
        # words like "mayor resigns scandal" must never match alone.
        return (score >= 0.40 and hits >= 2
                and (entity_hits + number_hits + date_hits) >= 1)
    return score >= 0.40 and hits >= 4



def _host(url: str) -> str:
    return (urllib.parse.urlparse(url or "").hostname or "").lower()


def _official_name(item: dict) -> str | None:
    """Readable official publisher name, or None if not official.

    Named institutions match on domain; any other *.gov.pk host is
    still a Pakistan government website and counts as official, with
    the index-reported source name (or the host) as publisher.
    """
    host = _host(item.get("url", ""))
    # Longest domain wins: bikes.punjab.gov.pk is the E-Bike Scheme,
    # not merely the generic Punjab government entry.
    for domain, name in sorted(OFFICIAL_SOURCES.items(),
                               key=lambda item: -len(item[0])):
        if host == domain or host.endswith("." + domain):
            return name
    if host.endswith(".gov.pk") or host == "gov.pk":
        return (item.get("source") or "").strip() or host
    alias = _SOURCE_NAME_ALIASES.get(
        (item.get("source") or "").strip().lower())
    if alias in OFFICIAL_SOURCES.values():
        return alias
    return None


def classify_source(url: str, source_name: str = "") -> dict:
    """Classify one retrieved link: official / fact-check / trusted.

    Used wherever a source arrives without a type (for example from
    the claim layer) so every shown source carries an honest type,
    publisher and website.  Unknown hosts stay "trusted news" only
    when they are on the trusted list; otherwise type is "website".
    """
    item = {"url": url or "", "source": source_name or "",
            "title": "", "snippet": ""}
    official = _official_name(item)
    if official:
        return {"source_type": "official", "publisher": official,
                "domain": _host(url)}
    canonical = _canonical_source(item)
    if canonical in _FACTCHECK_NAMES or _factcheck_name(item, canonical):
        return {"source_type": "fact-check",
                "publisher": _factcheck_name(item, canonical) or canonical,
                "domain": _host(url)}
    if canonical:
        return {"source_type": "trusted news", "publisher": canonical,
                "domain": _host(url)}
    return {"source_type": "website",
            "publisher": source_name or _host(url), "domain": _host(url)}


def _canonical_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url or "")
    return (f"{parsed.scheme.lower()}://{(parsed.hostname or '').lower()}"
            f"{parsed.path.rstrip('/')}")


def _title_words(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (title or "").lower())
            if len(w) > 2}


def dedupe_sources(matches: list[dict]) -> list[dict]:
    """One entry per real report, best source type kept.

    The same URL found by two searches, and copied/syndicated
    reports whose headlines are near-identical (>=70% word overlap),
    collapse into a single entry.  Official beats trusted news for
    the same supporting report; a fact-check is never merged into a
    news report it may be debunking.  Dropped copies are counted in
    ``syndicated_copies`` on the kept entry.  Result is ordered
    official first, then fact-checkers, then trusted outlets, each
    by relevance.
    """
    def priority(entry):
        kind = entry.get("source_type") or entry.get("kind") or ""
        kind = {"trusted": "trusted news",
                "factcheck": "fact-check"}.get(kind, kind)
        return (SOURCE_TYPE_PRIORITY.get(kind, 3),
                -(entry.get("relevance") or 0))

    kept: list[dict] = []
    for entry in sorted((dict(m) for m in matches
                         if isinstance(m, dict) and m.get("url")),
                        key=priority):
        kind = entry.get("source_type") or entry.get("kind") or ""
        kind = {"trusted": "trusted news",
                "factcheck": "fact-check"}.get(kind, kind)
        entry["source_type"] = kind
        duplicate_of = None
        for existing in kept:
            if _canonical_url(entry["url"]) == _canonical_url(
                    existing["url"]):
                duplicate_of = existing
                break
            same_stance = (kind == "fact-check") == (
                existing["source_type"] == "fact-check")
            if not same_stance:
                continue
            words, other = (_title_words(entry.get("title", "")),
                            _title_words(existing.get("title", "")))
            if words and other and len(words & other) / max(
                    len(words | other), 1) >= 0.7:
                duplicate_of = existing
                break
        if duplicate_of is not None:
            duplicate_of["syndicated_copies"] = (
                duplicate_of.get("syndicated_copies", 0) + 1)
            continue
        entry.setdefault("syndicated_copies", 0)
        kept.append(entry)
    return kept


def _prepare(items: list[dict], claim_info: dict, kind: str) -> list[dict]:
    prepared, seen = [], set()
    for item in items:
        canonical = _canonical_source(item)
        if kind == "official":
            canonical = _official_name(item)
            if canonical is None:
                continue
        elif kind == "trusted":
            if canonical is None or canonical in _FACTCHECK_NAMES:
                continue
            if _official_name(item):
                continue  # official group owns it; shown once there
        else:  # factcheck query: keep real fact-check items only
            canonical = _factcheck_name(item, canonical)
            if canonical is None:
                continue
        score = _relevance(item, claim_info)
        if not _is_meaningful(item, claim_info, score):
            continue
        key = (canonical, item["title"].lower()[:90])
        if key in seen:
            continue
        seen.add(key)
        entry = dict(item)
        entry["source"] = canonical or item["source"]
        entry["publisher"] = entry["source"]
        entry["domain"] = _host(item["url"])
        entry["kind"] = kind
        entry["source_type"] = {"official": "official",
                                "trusted": "trusted news",
                                "factcheck": "fact-check"}[kind]
        entry["relevance"] = round(score, 2)
        if kind == "factcheck":
            entry["debunks_claim"] = bool(
                _DEBUNK_RE.search(f"{item['title']} {item['snippet']}"))
        prepared.append(entry)
    prepared.sort(key=lambda e: -e["relevance"])
    capped, per_outlet = [], Counter()
    for entry in prepared:
        if per_outlet[entry["source"]] >= 2:
            continue
        per_outlet[entry["source"]] += 1
        capped.append(entry)
    return capped[:6]


# ----------------------------------------------------------------------

_COLLECTORS = (
    ("official", "Official Source Agent",
     "Official government/institution websites"),
    ("trusted", "External Website Research Agent",
     "Trusted news outlets"),
    ("factcheck", "Fact-Checking Agent", "Fact-checkers"),
)


def _collection_searches(status: str, reason: str,
                         domains_by_group: dict | None = None) -> list[dict]:
    domains_by_group = domains_by_group or {}
    return [{
        "collector": collector, "group": group, "source": label,
        "domains": list(domains_by_group.get(group) or []),
        "status": status, "reason": reason, "via": None,
        "raw_count": 0, "items_found": 0,
    } for group, collector, label in _COLLECTORS]


def search_evidence(headline: str, body: str, language_code: str = "en",
                    content_type: str = "article", fetcher=None) -> dict:
    """Run the evidence search and return the evidence verdict dict.

    Never raises: failures come back as state "unavailable".
    """
    base = {
        "state": "unavailable",
        "headline": "Evidence search unavailable",
        "summary": "",
        "claim": "",
        "query_terms": [],
        "official_matches": [],
        "trusted_matches": [],
        "factcheck_matches": [],
        "source_groups": {"official": 0, "trusted_news": 0,
                          "fact_checkers": 0,
                          "independent_sources": 0, "websites": []},
        "searched_with": None,
        "collection": {"status": "unavailable", "searches": []},
        "note": ("Evidence is separate from the writing-style model. "
                 "SignalLens searches official government/institution "
                 "websites first, then trusted news outlets and "
                 "fact-checkers on different websites; copied reports "
                 "are counted once. It shows what those sources have "
                 "published about this claim — it is not proof, and no "
                 "checker can promise 100%."),
    }
    if language_code == "pa":
        base["collection"] = {
            "status": "skipped",
            "searches": _collection_searches(
                "skipped",
                "Skipped for Punjabi text, so Punjabi script is not "
                "sent to outside search services.")}
        base.update(
            state="not_searched",
            headline="Evidence not searched for Punjabi",
            summary=("Live evidence search is not run for Punjabi text, "
                     "so only the writing-style result is shown. Check "
                     "the claim on a trusted outlet yourself."))
        return base
    if not evidence_enabled():
        base["summary"] = "Evidence search is switched off on this server."
        base["collection"] = {
            "status": "skipped",
            "searches": _collection_searches(
                "skipped", "Evidence search is switched off on this server.")}
        return base

    claim_info = extract_claim(headline, body)
    base["claim"] = claim_info["claim"]
    base["query_terms"] = claim_info["terms"]
    if len(claim_info["terms"]) < 3:
        base["collection"] = {
            "status": "skipped",
            "searches": _collection_searches(
                "skipped",
                "Not enough specific names or facts to search.")}
        base.update(
            state="not_found",
            headline="Not enough detail to search",
            summary=("The text has too few specific names or facts to "
                     "search for matching reports."))
        return base

    cache_key = (language_code + ":" + " ".join(
        claim_info["terms"]).lower())
    now = time.time()
    with _cache_lock:
        cached = _cache.get(cache_key)
        if cached and now - cached[0] < CACHE_TTL_SECONDS:
            return dict(cached[1])

    terms_text = _query_terms_text(claim_info["terms"])
    if claim_info.get("pakistan_context"):
        locale_word = "پاکستان" if language_code == "ur" else "Pakistan"
        if locale_word.lower() not in terms_text.lower():
            terms_text = f"{terms_text} {locale_word}".strip()
    official_query = terms_text + " (" + " OR ".join(
        f"site:{d}" for d in _OFFICIAL_SITES) + ")"
    trusted_query = terms_text + " (" + " OR ".join(
        f"site:{d}" for d in TRUSTED_OUTLETS) + ")"
    factcheck_query = terms_text + " (" + " OR ".join(
        f"site:{d}" for d in _FACTCHECK_SITES) + ")"
    fetch = fetcher or _fetch_rss
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            official_future = pool.submit(
                _search_detailed, official_query, fetch, language_code)
            trusted_future = pool.submit(
                _search_detailed, trusted_query, fetch, language_code)
            factcheck_future = pool.submit(
                _search_detailed, factcheck_query, fetch, language_code)
            official_items, official_via, official_answered = \
                official_future.result(timeout=SEARCH_TIMEOUT * 3)
            trusted_items, trusted_via, trusted_answered = \
                trusted_future.result(timeout=SEARCH_TIMEOUT * 3)
            factcheck_items, factcheck_via, factcheck_answered = \
                factcheck_future.result(timeout=SEARCH_TIMEOUT * 3)
    except Exception:
        base["summary"] = ("The live search did not answer in time. "
                           "The writing-style result above still stands.")
        base["collection"] = {
            "status": "unavailable",
            "searches": _collection_searches(
                "unavailable", "The live search did not answer in time.",
                {"official": _OFFICIAL_SITES,
                 "trusted": sorted(TRUSTED_OUTLETS),
                 "factcheck": _FACTCHECK_SITES})}
        return base

    if not (official_answered or trusted_answered or factcheck_answered):
        base["summary"] = ("The live search could not be reached. "
                           "The writing-style result above still stands — "
                           "check a trusted outlet yourself.")
        base["collection"] = {
            "status": "unavailable",
            "searches": _collection_searches(
                "unavailable", "The live search could not be reached.",
                {"official": _OFFICIAL_SITES,
                 "trusted": sorted(TRUSTED_OUTLETS),
                 "factcheck": _FACTCHECK_SITES})}
        return base

    official = _prepare(official_items, claim_info, "official")
    trusted = _prepare(trusted_items, claim_info, "trusted")
    factchecks = _prepare(factcheck_items, claim_info, "factcheck")
    # Different websites, one entry per real report: the same story
    # copied across outlets (or found by two searches) counts once,
    # and the official version is the one kept.
    supporting = dedupe_sources(official + trusted)
    official = [m for m in supporting if m["source_type"] == "official"]
    trusted = [m for m in supporting
               if m["source_type"] == "trusted news"]
    factchecks = dedupe_sources(factchecks + supporting)
    factchecks = [m for m in factchecks
                  if m["source_type"] == "fact-check"]
    # A debunk only drives the headline state on a strong match; a
    # weak same-number/same-name fact-check is listed, not headlined.
    debunks = [f for f in factchecks
               if f.get("debunks_claim") and f["relevance"] >= 0.5]
    outlets = sorted({t["source"] for t in trusted})
    official_names = sorted({t["source"] for t in official})
    independent = len(supporting)  # deduped: copies counted once
    websites = sorted({m["domain"] for m in supporting + factchecks
                       if m.get("domain")})

    base.update(
        official_matches=official,
        trusted_matches=trusted,
        factcheck_matches=factchecks,
        searched_with=trusted_via or official_via or factcheck_via,
        trusted_outlet_count=len(outlets),
        official_source_count=len(official_names),
        independent_source_count=independent,
        source_groups={
            "official": len(official),
            "trusted_news": len(trusted),
            "fact_checkers": len(factchecks),
            "independent_sources": independent,
            "websites": websites,
        },
    )
    _search_meta = {
        "official": (official_via, official_answered,
                     len(official_items), len(official),
                     list(_OFFICIAL_SITES)),
        "trusted": (trusted_via, trusted_answered,
                    len(trusted_items), len(trusted),
                    sorted(TRUSTED_OUTLETS)),
        "factcheck": (factcheck_via, factcheck_answered,
                      len(factcheck_items), len(factchecks),
                      list(_FACTCHECK_SITES)),
    }
    _searches = []
    for _group, _collector, _label in _COLLECTORS:
        _via, _answered, _raw, _found, _domains = _search_meta[_group]
        if _found:
            _status, _reason = "collected", ""
        elif _answered:
            _status = "searched_nothing_relevant"
            _reason = ("Searched; no relevant matching report was "
                       "collected from these websites.")
        else:
            _status = "unavailable"
            _reason = "This search did not answer."
        _searches.append({
            "collector": _collector, "group": _group, "source": _label,
            "domains": _domains, "status": _status, "reason": _reason,
            "via": _via, "raw_count": _raw, "items_found": _found})
    base["collection"] = {
        "status": ("completed" if any(
            s["status"] == "collected" for s in _searches)
            else "searched"),
        "searches": _searches}
    speech = content_type == "youtube_transcript"
    speech_note = (" Searched from the video title and key spoken terms; "
                   "speech claims are harder to match exactly." if speech else "")

    if debunks and supporting:
        base.update(
            state="mixed",
            headline="Mixed evidence — read before sharing",
            summary=(f"A fact-check appears to debunk this claim, while "
                     f"{independent} independent official/trusted "
                     f"source(s) also report something similar. Open "
                     f"the fact-check first — the reports may be about "
                     f"a different detail."
                     + speech_note))
    elif debunks:
        base.update(
            state="fact_check_found",
            headline="Fact-check found — claim appears debunked",
            summary=(f"{debunks[0]['source']} has published a fact-check "
                     f"matching this claim with false/misleading wording. "
                     f"Open it before sharing." + speech_note))
    elif factchecks:
        base.update(
            state="fact_check_found",
            headline="Fact-check found on this claim",
            summary=(f"{factchecks[0]['source']} has checked a matching "
                     f"claim. Open the fact-check to see its verdict."
                     + speech_note))
    elif independent >= 2:
        names = official_names + outlets
        base.update(
            state="supported",
            headline=("Supported by official and trusted sources"
                      if official_names else
                      "Supported by trusted outlets"),
            summary=(f"Matching reports were found from {independent} "
                     f"independent sources on different websites "
                     f"({', '.join(names[:4])}); copied reports were "
                     f"counted once. That corroborates the story; it "
                     f"is still not a guarantee every detail is right."
                     + speech_note))
    elif independent == 1:
        only = supporting[0]
        base.update(
            state="one_trusted",
            headline=("Found on an official source"
                      if only["source_type"] == "official" else
                      "Found on one trusted outlet"),
            summary=(f"A matching report was found on {only['source']}. "
                     f"Only one source supports this claim, so it is "
                     f"not final proof — a second independent report "
                     f"would be stronger." + speech_note))
    else:
        base.update(
            state="not_found",
            headline="No matching report found",
            summary=("No matching report was found on the official "
                     "websites, trusted outlets or fact-checkers "
                     "searched. That does not "
                     "prove the story false — it may be new, local, or "
                     "worded differently — but treat it as unverified."
                     + speech_note))

    with _cache_lock:
        if len(_cache) >= CACHE_MAX_ENTRIES:
            _cache.clear()
        _cache[cache_key] = (now, dict(base))
    return base
