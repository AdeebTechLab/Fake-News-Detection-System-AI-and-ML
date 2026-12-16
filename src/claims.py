"""Phase 4 deterministic claim-by-claim verification.

The ML model judges writing style for the whole input.  This module
does the separate, slower job: split English/Urdu text into individual
factual claims, search each claim with the existing live evidence
search (``src.evidence``), and report a per-claim status with the
supporting/contradicting source links that were actually retrieved.

Strict, neutral fact-checking editor rules, enforced in code:
1. Verify each claim using ONLY the provided/retrieved search
   evidence. Never guess or invent facts, dates, or source links.
2. Separate writing style from factual truth: even calm text can be
   false, and emotional text can be true.
3. Missing evidence is UNVERIFIED, never CONTRADICTED or FAKE.
4. One single news source alone is not final proof -> at most
   PARTLY SUPPORTED, with an explicit one-source note. SUPPORTED
   needs two *independent* (non-syndicated) trusted reports or a
   supporting fact-check plus a trusted report.
5. Check dates carefully: an old event presented as new is
   OUT OF CONTEXT, even when trusted outlets reported it at the time.
- A fact-check is read by its own verdict wording (false / misleading
  / partly / out of context / true), not just its existence.
- Punjabi script text is never extracted, searched or echoed here;
  Roman Urdu is refused upstream by the predictor and never reaches
  this module as a supported language.
- Search load is bounded: at most ``SIGNALLENS_MAX_CLAIMS`` claims
  (default 4, hard cap 6) are searched, sequentially, and the
  evidence module's 10-minute cache is reused.
"""

from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime, timezone
from urllib.parse import urlparse

from src.content_signals import date_context, has_breaking_language
from src.evidence import search_evidence

STATUSES = (
    "SUPPORTED", "CONTRADICTED", "PARTLY SUPPORTED", "MISLEADING",
    "OUT OF CONTEXT", "MIXED EVIDENCE", "UNVERIFIED",
    "VERIFICATION UNAVAILABLE",
)

# Shared with CrewAI Deep Check (src.deep_check) so the deterministic
# layer and the agents follow exactly the same editor rules.
STRICT_EDITOR_RULES = (
    "You are a strict, neutral news fact-checking editor. Verify "
    "each claim using ONLY the provided search evidence. "
    "1. Never guess or invent facts, dates, or source links. "
    "2. Separate writing style from factual truth: even calm text "
    "can be false, and emotional text can be true. "
    "3. Missing evidence must be labeled UNVERIFIED, never "
    "CONTRADICTED or FAKE. "
    "4. One single news source alone is not final proof; note if "
    "only one source supports the claim and use at most "
    "PARTLY SUPPORTED for it. "
    "5. Check dates carefully: if an old event is presented as "
    "new, label it OUT OF CONTEXT."
)

STYLE_VS_TRUTH_NOTE = (
    "Writing style is separate from factual truth: calm text can "
    "still be false, and emotional text can still be true. "
    "Claim verification uses only retrieved search evidence; "
    "missing evidence is UNVERIFIED, never fake, one source alone "
    "is not final proof, and no checker can promise 100%."
)


def two_sentences(text: str) -> str:
    """Keep a reason/explanation to at most two plain sentences."""
    cleaned = " ".join(str(text or "").split())
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return " ".join(parts[:2]).strip()


def entities_dates_numbers(entities: dict) -> list[str]:
    """Flat key names/places/dates/numbers checked for a claim."""
    flat: list[str] = []
    for key in ("names", "organisations", "locations", "dates",
                "numbers"):
        for value in (entities or {}).get(key) or []:
            value = _screen_safe(value)
            if value and value not in flat:
                flat.append(value)
    return flat

_REMOVED_SCRIPT_RE = re.compile("[\u0900-\u097f\ua8e0-\ua8ff\u0a00-\u0a7f]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟۔])\s+|\n+")
_NUMBER_RE = re.compile(
    r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|\b\d+(?:\.\d+)?%?"
    r"|[\u06f0-\u06f9]+(?:[.,][\u06f0-\u06f9]+)?")
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}\s+)?(?:January|February|March|April|May|June|July|"
    r"August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|"
    r"Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+\d{1,2}(?:st|nd|rd|th)?"
    r"(?:,?\s+\d{4})?\b"
    r"|\b\d{1,2}\s+(?:January|February|March|April|May|June|July|"
    r"August|September|October|November|December)\s+\d{4}\b"
    r"|\b(?:19|20)\d{2}-\d{2}-\d{2}\b|\b(?:19|20)\d{2}\b",
    re.IGNORECASE)
_ENTITY_RE = re.compile(
    r"\b(?:[A-Z][a-z]+(?:\s+(?:of|the|and|for)\s+|\s+)){1,4}[A-Z][a-z]+\b"
    r"|\b[A-Z]{2,}(?:\s+[A-Z]{2,})*\b")
_ORG_SUFFIX_RE = re.compile(
    r"\b(Ministry|Commission|Assembly|Parliament|Court|University|"
    r"Hospital|Bank|Authority|Department|Council|Government|Police|"
    r"Army|Navy|Force|Board|Agency|Institute|Party|League|Movement)\b")

_LOCATIONS = (
    "Pakistan", "Karachi", "Lahore", "Islamabad", "Rawalpindi",
    "Peshawar", "Quetta", "Multan", "Faisalabad", "Hyderabad",
    "Bahawalpur", "Gujranwala", "Sialkot", "Sargodha", "Sukkur",
    "Larkana", "Mardan", "Abbottabad", "Gilgit", "Muzaffarabad",
    "Punjab", "Sindh", "Balochistan", "Khyber Pakhtunkhwa", "KPK",
    "Azad Kashmir", "India", "Delhi", "Mumbai", "China", "Beijing",
    "United States", "Washington", "New York", "United Kingdom",
    "London", "Afghanistan", "Kabul", "Iran", "Tehran", "Saudi Arabia",
    "Riyadh", "Dubai", "UAE", "Turkey", "Ankara", "Gaza", "Israel",
    "Palestine", "Ukraine", "Russia", "Moscow", "Kyiv",
)
_LOCATION_RE = re.compile(
    r"\b(" + "|".join(re.escape(x) for x in _LOCATIONS) + r")\b")

# Opinion / non-verifiable markers: a sentence that is only opinion is
# not a factual claim.  Strong factual anchors (numbers/dates/names)
# can still rescue a mixed sentence.
_OPINION_RE = re.compile(
    r"\b(i think|i believe|in my opinion|should|must resign|shameful|"
    r"disgrace|wonderful|terrible|amazing|pathetic|corrupt to the core|"
    r"best ever|worst ever)\b", re.IGNORECASE)
_OPINION_URDU = ("میرے خیال میں", "میری رائے", "ہونا چاہیے", "شرمناک")
_FACTUAL_VERB_RE = re.compile(
    r"\b(said|announced|approved|signed|killed|died|injured|arrested|"
    r"launched|opened|closed|increased|decreased|rose|fell|won|lost|"
    r"elected|appointed|resigned|banned|allowed|ordered|decided|"
    r"reported|confirmed|denied|started|ended|reached|hit|struck|"
    r"released|published|voted|passed|rejected|agreed|met|visited|"
    r"will|has|have|had|is|are|was|were)\b", re.IGNORECASE)
_FACTUAL_URDU = (
    "اعلان", "کہا", "منظور", "ہلاک", "زخمی", "گرفتار", "شروع",
    "مقرر", "مستعفی", "فیصلہ", "جاری", "منعقد", "کامیاب",
)

# Fact-check verdict wording, read from the fact-check's own title /
# snippet.  Order matters: partly/out-of-context before plain false.
_VERDICT_PATTERNS = (
    ("partly", re.compile(
        r"partly (true|false)|partially (true|false|correct)|"
        r"half[- ]true|mixture of", re.I)),
    ("out_of_context", re.compile(
        r"out of context|old (video|photo|image|picture)|"
        r"from \d{4}|not (recent|new)|recycled", re.I)),
    ("misleading", re.compile(r"\bmisleading\b", re.I)),
    ("false", re.compile(
        r"\b(false|fake|fabricated|doctored|ai[- ]generated|hoax|"
        r"no evidence|not true|untrue|debunk\w*|did not happen|"
        r"claim is false)\b", re.I)),
    ("true", re.compile(
        r"fact check:?\s*(true|correct)|claim is (true|correct)|"
        r"\bverified\b|\bconfirmed\b", re.I)),
)


def _screen_safe(value) -> str:
    return " ".join(_REMOVED_SCRIPT_RE.sub(" ", str(value or "")).split())


def max_claims() -> int:
    try:
        return min(max(int(os.environ.get(
            "SIGNALLENS_MAX_CLAIMS", "4")), 1), 6)
    except ValueError:
        return 4


def claims_enabled() -> bool:
    return os.environ.get("SIGNALLENS_CLAIMS", "1") != "0"


# ----------------------------------------------------------------------
# Deterministic claim extraction (English + Urdu)
# ----------------------------------------------------------------------
def _entities(text: str) -> dict:
    names, organisations = [], []
    for match in _ENTITY_RE.findall(text):
        name = " ".join(match.split()).strip(" ,")
        if len(name) < 3 or name in names or name in organisations:
            continue
        if _ORG_SUFFIX_RE.search(name):
            organisations.append(name)
        elif " " in name or name.isupper():
            names.append(name)
    locations = []
    for loc in _LOCATION_RE.findall(text):
        if loc not in locations:
            locations.append(loc)
    dates = []
    for found in _DATE_RE.findall(text):
        value = " ".join(str(found).split())
        if value and value not in dates:
            dates.append(value)
    numbers = []
    for num in _NUMBER_RE.findall(text):
        if num not in numbers:
            numbers.append(num)
    return {
        "names": names[:6],
        "organisations": organisations[:6],
        "locations": locations[:6],
        "dates": dates[:6],
        "numbers": numbers[:8],
    }


def _is_factual(sentence: str, entities: dict) -> bool:
    words = sentence.split()
    if len(words) < 5 or len(sentence) < 25:
        return False
    if sentence.rstrip().endswith(("?", "؟")):
        return False
    anchors = (len(entities["names"]) + len(entities["organisations"])
               + len(entities["locations"]) + len(entities["dates"])
               + len(entities["numbers"]))
    opinion = bool(_OPINION_RE.search(sentence)) or any(
        marker in sentence for marker in _OPINION_URDU)
    if opinion and anchors == 0:
        return False
    factual = bool(_FACTUAL_VERB_RE.search(sentence)) or any(
        marker in sentence for marker in _FACTUAL_URDU)
    return factual or anchors >= 2


def extract_claims(headline: str, body: str,
                   language_code: str = "en",
                   limit: int | None = None) -> list[dict]:
    """Split text into individual factual claims, deterministically.

    Headline first (when it is itself a factual statement), then body
    sentences in original order.  Duplicates and pure-opinion or
    question sentences are dropped.  Punjabi returns [] — its script
    is never extracted or echoed by this layer.
    """
    if language_code == "pa":
        return []
    limit = limit or max_claims()
    headline = _screen_safe(headline)
    body = _screen_safe(body)
    candidates: list[str] = []
    if headline:
        candidates.append(headline.rstrip("."))
    for part in _SENTENCE_SPLIT_RE.split(body):
        part = " ".join(part.split()).strip()
        if part:
            candidates.append(part)

    claims, seen = [], set()
    for sentence in candidates:
        sentence = sentence[:400].strip()
        key = re.sub(r"\W+", " ", sentence.lower()).strip()
        if not key or key in seen:
            continue
        entities = _entities(sentence)
        if not _is_factual(sentence, entities):
            continue
        seen.add(key)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
        claims.append({
            "claim_id": f"c{len(claims) + 1}-{digest}",
            "text": sentence,
            "language": language_code,
            "entities": entities,
        })
        if len(claims) >= limit:
            break
    return claims


# ----------------------------------------------------------------------
# Evidence shaping: syndication grouping + fact-check verdicts
# ----------------------------------------------------------------------
def _normalised_title(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (title or "").lower())
            if len(w) > 2}


def _group_syndicated(matches: list[dict]) -> list[dict]:
    """Group near-identical reports; copied wire copy is one source.

    Two trusted reports with >=70% title-word overlap (or the same
    canonical URL) share a ``syndication_group``.  Independence is
    counted by group, not by outlet name.
    """
    grouped: list[dict] = []
    groups: list[set[str]] = []
    for match in matches:
        entry = dict(match)
        title_words = _normalised_title(entry.get("title", ""))
        url = (entry.get("url") or "").split("?")[0].rstrip("/")
        assigned = None
        for index, (words, urls) in enumerate(groups):
            overlap = (len(title_words & words)
                       / max(len(title_words | words), 1))
            if url and url in urls or overlap >= 0.7:
                assigned = index
                words |= title_words
                urls.add(url)
                break
        if assigned is None:
            assigned = len(groups)
            groups.append((set(title_words), {url}))
        entry["syndication_group"] = assigned + 1
        grouped.append(entry)
    counts: dict[int, int] = {}
    for entry in grouped:
        counts[entry["syndication_group"]] = \
            counts.get(entry["syndication_group"], 0) + 1
    for entry in grouped:
        entry["syndicated_copies"] = counts[entry["syndication_group"]] - 1
    return grouped


def factcheck_verdict(item: dict) -> str:
    """Read a fact-check's own verdict: false/misleading/partly/
    out_of_context/true/unknown.  Never guessed beyond its wording."""
    wording = f"{item.get('title', '')} {item.get('snippet', '')}"
    for verdict, pattern in _VERDICT_PATTERNS:
        if pattern.search(wording):
            return verdict
    if item.get("debunks_claim"):
        return "false"
    return "unknown"


def _source_entry(item: dict, retrieved_at: str) -> dict:
    return {
        "publisher": _screen_safe(
            item.get("publisher") or item.get("source")),
        "source_type": _screen_safe(item.get("source_type")) or None,
        "domain": _screen_safe(item.get("domain")) or None,
        "title": _screen_safe(item.get("title")),
        "url": item.get("url"),
        "published_at": _screen_safe(item.get("published")) or None,
        "retrieved_at": retrieved_at,
        "relevance": item.get("relevance"),
        "snippet": _screen_safe(item.get("snippet"))[:320],
        "syndication_group": item.get("syndication_group"),
        "syndicated_copies": item.get("syndicated_copies", 0),
    }


def _claim_status(evidence: dict, supporting: list[dict],
                  contradicting: list[dict], verdicts: list[str],
                  old_context: bool,
                  publication_context: dict | None = None
                  ) -> tuple[str, str]:
    state = evidence.get("state")
    independent = len({s["syndication_group"] for s in supporting})
    strong_false = "false" in verdicts
    # Rule 5 first: the source's own old date + breaking wording is
    # provided evidence, so this holds even if search is down or
    # trusted outlets reported the event at the time.
    if old_context:
        context = publication_context or {}
        when = context.get("published_at") or "an old date"
        age = context.get("age_days")
        age_text = f" ({age} days ago)" if isinstance(age, int) else ""
        return ("OUT OF CONTEXT",
                f"This was published on {when}{age_text} but is "
                "presented as new/breaking, so it is old material "
                "shared out of context. Check the original date "
                "and context before sharing.")
    if state in {"unavailable", "not_searched"}:
        return ("VERIFICATION UNAVAILABLE",
                "Live evidence search could not run for this claim, so "
                "no verification verdict is possible. That is not a "
                "sign the claim is false.")
    if "out_of_context" in verdicts and not supporting:
        return ("OUT OF CONTEXT",
                "A fact-check says this material is old or shared "
                "without its original context. Open it before sharing.")
    if strong_false and supporting:
        return ("MIXED EVIDENCE",
                "A fact-check debunks this claim while trusted outlets "
                "report something similar. Open the fact-check first — "
                "the reports may differ on a key detail.")
    if strong_false:
        return ("CONTRADICTED",
                "One fact-check matching this claim gives a false/"
                "debunked verdict; that single fact-check is the "
                "contradicting source. Open it to see exactly what "
                "was checked.")
    if "misleading" in verdicts and supporting:
        return ("MIXED EVIDENCE",
                "Trusted outlets report this, but a fact-check calls "
                "the claim misleading. Read both before sharing.")
    if "misleading" in verdicts:
        return ("MISLEADING",
                "One fact-check matching this claim calls it "
                "misleading; that single fact-check is the source. "
                "Open it to see what context is missing.")
    if "partly" in verdicts:
        return ("PARTLY SUPPORTED",
                "A fact-check rates this claim only partly true. Open "
                "it to see which part does not hold up.")
    if "true" in verdicts and independent >= 1:
        return ("SUPPORTED",
                "A fact-check supports this claim and trusted outlets "
                "also report it. That is strong corroboration, still "
                "not a guarantee every detail is right.")
    if "true" in verdicts:
        return ("PARTLY SUPPORTED",
                "Only one source supports this claim: a fact-check "
                "whose verdict supports it, with no matching trusted "
                "report. One source alone is not final proof.")
    if independent >= 2:
        return ("SUPPORTED",
                f"Matching reports were found from {independent} "
                "independent official/trusted sources (copied/syndicated "
                "reports counted once). Corroboration is not proof, "
                "but this claim is well supported.")
    if independent == 1:
        return ("PARTLY SUPPORTED",
                "Only one source supports this claim: one independent "
                "official/trusted report matches it. One source alone is not "
                "final proof — a second independent report would be "
                "stronger.")
    if verdicts:
        return ("UNVERIFIED",
                "A fact-check touches this claim but its verdict "
                "wording is unclear from the search result. Open it "
                "before deciding.")
    return ("UNVERIFIED",
            "No matching official/trusted report or fact-check was found for "
            "this claim in the retrieved evidence. Missing evidence "
            "is UNVERIFIED, never fake — it may be new, local, or "
            "worded differently.")


# ----------------------------------------------------------------------
def verify_claims(headline: str, body: str, language_code: str = "en",
                  content_type: str = "article",
                  source: dict | None = None,
                  search_fn=None, limit: int | None = None) -> dict:
    """Extract claims and verify each against live evidence.

    ``search_fn`` is injectable for tests and must match
    ``evidence.search_evidence``'s signature.  Never raises.
    """
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    base = {
        "state": "unavailable",
        "overall_status": "VERIFICATION UNAVAILABLE",
        "summary": "",
        "claims": [],
        "claim_count": 0,
        "status_counts": {},
        "note": STYLE_VS_TRUTH_NOTE,
        "editor_rules": STRICT_EDITOR_RULES,
        "retrieved_at": retrieved_at,
    }
    if language_code == "pa":
        base.update(
            state="not_searched",
            summary=("Claim verification is not run for Punjabi text, "
                     "so only the writing-style result is shown."))
        return base
    if not claims_enabled():
        base["summary"] = "Claim verification is switched off on this server."
        return base

    extracted = extract_claims(headline, body, language_code, limit)
    if not extracted:
        base.update(
            state="no_claims",
            overall_status="UNVERIFIED",
            summary=("No clear factual claim could be separated from "
                     "this text, so there is nothing specific to "
                     "verify claim by claim."))
        return base

    # Old-news context from the source page, when known.
    dates = date_context((source or {}).get("published_at"),
                         headline, body)
    old_context = bool(dates["is_old"] and dates["breaking_language"])
    publication_context = {
        "publisher": _screen_safe((source or {}).get("publisher")) or None,
        "published_at": dates["published_at"],
        "age_days": dates["age_days"],
        "is_old": dates["is_old"],
        "breaking_language": dates["breaking_language"],
        "old_news_warning": dates["old_news_warning"],
    }

    search = search_fn or search_evidence
    verified = []
    for claim in extracted:
        try:
            evidence = search(claim["text"], claim["text"],
                              language_code=language_code,
                              content_type=content_type)
        except Exception:
            evidence = {"state": "unavailable", "official_matches": [],
                        "trusted_matches": [], "factcheck_matches": []}
        # Official sources first, then trusted outlets from different
        # websites; syndication grouping counts copied reports once.
        trusted = _group_syndicated(
            [m for m in ((evidence.get("official_matches") or [])
                         + (evidence.get("trusted_matches") or []))
             if isinstance(m, dict) and str(m.get("url", "")).startswith(
                 ("http://", "https://"))])
        factchecks = [m for m in (evidence.get("factcheck_matches") or [])
                      if isinstance(m, dict)
                      and str(m.get("url", "")).startswith(
                          ("http://", "https://"))]
        verdicts = []
        supporting, contradicting, factcheck_entries = [], [], []
        for item in trusted:
            supporting.append(_source_entry(item, retrieved_at))
        for item in factchecks:
            verdict = factcheck_verdict(item)
            # Only strong matches may drive a status; weak same-name
            # fact-checks are listed as neutral context.
            if (item.get("relevance") or 0) >= 0.5:
                verdicts.append(verdict)
            entry = _source_entry(item, retrieved_at)
            entry["factcheck_verdict"] = verdict
            factcheck_entries.append(entry)
            # Only a strong match may be listed as contradicting;
            # a weak same-name fact-check stays neutral context.
            if verdict in {"false", "misleading", "out_of_context"} \
                    and (item.get("relevance") or 0) >= 0.5:
                contradicting.append(entry)
        status, explanation = _claim_status(
            evidence, supporting, contradicting, verdicts, old_context,
            publication_context)
        explanation = two_sentences(explanation)
        independent = len({s["syndication_group"] for s in supporting})
        # Rule 4: say plainly when only one source backs the claim.
        single_source = (
            independent == 1 and not contradicting) or (
            independent == 0 and len(factcheck_entries) == 1
            and status in {"PARTLY SUPPORTED", "MISLEADING",
                           "CONTRADICTED", "OUT OF CONTEXT"})
        supporting_sources = list(dict.fromkeys(
            s["url"] for s in supporting if s.get("url")))
        contradicting_sources = list(dict.fromkeys(
            s["url"] for s in contradicting if s.get("url")))
        verified.append({
            "claim_id": claim["claim_id"],
            # Strict-editor JSON fields (exact names requested).
            "claim": claim["text"],
            "entities_dates_numbers": entities_dates_numbers(
                claim["entities"]),
            "status": status,
            "reason": explanation,
            "supporting_sources": supporting_sources,
            "contradicting_sources": contradicting_sources,
            "single_source": bool(single_source),
            "single_source_note": (
                "Only one source supports this claim; one source "
                "alone is not final proof."
                if single_source and supporting_sources else
                "Only one source is behind this verdict; open it "
                "before deciding."
                if single_source else None),
            # Phase 4 fields kept for UI/API/MongoDB compatibility.
            "text": claim["text"],
            "language": claim["language"],
            "entities": claim["entities"],
            "publication_context": publication_context,
            "explanation": explanation,
            "evidence_state": evidence.get("state"),
            "independent_source_count": independent,
            "supporting_evidence": supporting,
            "contradicting_evidence": contradicting,
            "factcheck_evidence": factcheck_entries,
        })

    counts: dict[str, int] = {}
    for claim in verified:
        counts[claim["status"]] = counts.get(claim["status"], 0) + 1
    # Overall: worst signal wins, but never stronger than the claims.
    if counts.get("CONTRADICTED") and (
            counts.get("SUPPORTED") or counts.get("PARTLY SUPPORTED")):
        overall = "MIXED EVIDENCE"
    elif counts.get("MIXED EVIDENCE"):
        overall = "MIXED EVIDENCE"
    elif counts.get("CONTRADICTED"):
        overall = "CONTRADICTED"
    elif counts.get("OUT OF CONTEXT"):
        overall = "OUT OF CONTEXT"
    elif counts.get("MISLEADING"):
        overall = "MISLEADING"
    elif counts.get("SUPPORTED") == len(verified):
        overall = "SUPPORTED"
    elif counts.get("SUPPORTED") or counts.get("PARTLY SUPPORTED"):
        overall = "PARTLY SUPPORTED"
    elif counts.get("VERIFICATION UNAVAILABLE") == len(verified):
        overall = "VERIFICATION UNAVAILABLE"
    else:
        overall = "UNVERIFIED"

    parts = [f"{count} {status.lower()}"
             for status, count in counts.items()]
    base.update(
        state="completed",
        overall_status=overall,
        summary=(f"{len(verified)} factual claim(s) checked "
                 f"separately: {', '.join(parts)}. Open the source "
                 "links under each claim before sharing."),
        claims=verified,
        claim_count=len(verified),
        status_counts=counts,
        publication_context=publication_context,
    )
    return base
