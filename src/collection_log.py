"""Where data was collected: honest on-screen transparency log.

Every row is built only from what actually happened in this run:
evidence search metadata, knowledge-source per-website statuses,
and the local model/dataset records.  A source that was not
searched is labelled skipped with the reason; a search that did
not answer is unavailable; a search that answered with nothing
relevant says so.  No searched source, count, or link is invented.
"""

from __future__ import annotations

import re
import urllib.parse

_REMOVED_SCRIPT_RE = re.compile(
    "[\u0900-\u097f\ua8e0-\ua8ff\u0a00-\u0a7f]+")

STATUS_LABELS = {
    "collected": "Collected",
    "searched_nothing_relevant": "Searched, nothing relevant",
    "unavailable": "Unavailable",
    "skipped": "Skipped",
}

KNOWLEDGE_WEBSITES = [
    ("Wikipedia", ["en.wikipedia.org"]),
    ("IMF", ["imf.org"]),
    ("Pakpedia", ["pakpedia.pk"]),
    ("Urdu Wikipedia", ["ur.wikipedia.org"]),
    ("HEC National Digital Library",
     ["digitallibrary.edu.pk", "hec.gov.pk"]),
    ("UrduPoint", ["urdupoint.com"]),
    ("ELIB.PK", ["elib.pk"]),
]

_EVIDENCE_GROUPS = [
    ("official", "Official Source Agent", "official_matches"),
    ("trusted", "External Website Research Agent", "trusted_matches"),
    ("factcheck", "Fact-Checking Agent", "factcheck_matches"),
]


def _safe(value, limit=400) -> str:
    return " ".join(_REMOVED_SCRIPT_RE.sub(
        " ", str(value or "")).split())[:limit]


def _host(url: str) -> str:
    return (urllib.parse.urlparse(url or "").hostname or "").lower()


def _item(item: dict) -> dict | None:
    if not isinstance(item, dict):
        return None
    url = str(item.get("url") or "")
    title = _safe(item.get("title"), 220)
    if not title:
        return None
    if url and not url.startswith(("http://", "https://")):
        return None
    return {
        "title": title,
        "url": url or None,
        "publisher": _safe(item.get("publisher")
                           or item.get("source"), 80),
        "domain": _safe(item.get("domain"), 80) or _host(url),
        "published": _safe(item.get("published")
                           or item.get("published_at"), 40) or None,
        "syndicated_copies": item.get("syndicated_copies", 0),
    }


def _row(collector, source, domains, status, items, reason="",
         via=None) -> dict:
    clean_items = [x for x in (_item(i) for i in items or []) if x]
    if status not in STATUS_LABELS:
        status = "unavailable"
    if clean_items and status != "collected":
        status = "collected"
    domains = [_safe(d, 80) for d in domains or [] if _safe(d, 80)]
    return {
        "collector": _safe(collector, 80),
        "source": _safe(source, 100),
        "domain": domains[0] if domains else "",
        "domains": domains,
        "status": status,
        "status_label": STATUS_LABELS[status],
        "items_found": len(clean_items),
        "reason": _safe(reason, 300),
        "via": _safe(via, 60) or None,
        "items": clean_items,
    }


def _local_rows(ml: dict, transformer: dict,
                dataset_record: dict | None) -> list[dict]:
    language = ml.get("language") or {}
    if isinstance(language, str):
        language = {"name": language}
    code = _safe(ml.get("language_code") or language.get("code")
                 or "en", 10)
    prefix = "" if code == "en" else f"{code}_"
    metrics = ("models/metrics.json" if code == "en"
               else "models/metrics_multilingual.json")
    record = dataset_record if isinstance(dataset_record, dict) else {}
    dataset_name = _safe(record.get("dataset_name"), 200)
    dataset_items = [{
        "title": dataset_name or (
            f"{_safe(language.get('name') or ml.get('language') or 'English', 40)} "
            "dataset/model record (local metrics file)"),
        "publisher": "Local project files",
        "domain": metrics,
        "published": "",
    }]
    if record.get("articles_used"):
        dataset_items[0]["title"] += (
            f" · {record['articles_used']} articles used")
    rows = [_row(
        "Dataset and Model Agent",
        "Local dataset/model record",
        [metrics, f"models/{prefix}model.pkl",
         f"models/{prefix}vectorizer.pkl"],
        "collected", dataset_items,
        reason="Read from local project files on this server; "
               "not collected from a website.")]

    verdict = _safe(ml.get("verdict"), 80)
    confidence = ml.get("confidence_percent")
    ml_title = "TF-IDF + Logistic Regression pattern score"
    if verdict:
        ml_title += f": {verdict}"
    if confidence is not None:
        ml_title += f" ({confidence}%)"
    rows.append(_row(
        "TF-IDF ML model (local)",
        "Local trained model",
        [f"models/{prefix}model.pkl",
         f"models/{prefix}vectorizer.pkl"],
        "collected",
        [{"title": ml_title, "publisher": "Local project files",
          "domain": f"models/{prefix}model.pkl", "published": ""}],
        reason="Scored locally; writing-pattern opinion only, "
               "not evidence."))

    trans = transformer if isinstance(transformer, dict) else {}
    available = bool(trans.get("available"))
    location = _safe(trans.get("location"), 120)
    if available:
        title = "Local transformer second opinion"
        if trans.get("leaning"):
            title += f": {_safe(trans.get('leaning'), 20)}"
        if trans.get("confidence_percent") is not None:
            title += f" ({trans['confidence_percent']}%)"
        rows.append(_row(
            "Transformer model (local)",
            "Local trained transformer",
            [location or "signallens-transformer-output / "
                         "models/transformer"],
            "collected",
            [{"title": title, "publisher": "Local project files",
              "domain": location or "local transformer folder",
              "published": ""}],
            reason="Scored locally; second pattern opinion only, "
                   "not evidence."))
    else:
        state = _safe(trans.get("state"), 60)
        status = ("skipped" if state in {
            "disabled", "language_not_supported", "text_too_short"}
            else "unavailable")
        rows.append(_row(
            "Transformer model (local)",
            "Local trained transformer",
            [location or "signallens-transformer-output / "
                         "models/transformer"],
            status, [],
            reason=_safe(trans.get("message")
                         or trans.get("reason")
                         or "Transformer second opinion unavailable.",
                         300)))
    return rows


def _evidence_rows(evidence: dict | None, language_code: str) -> list[dict]:
    evidence = evidence if isinstance(evidence, dict) else {}
    searches = {}
    for search in ((evidence.get("collection") or {})
                   .get("searches") or []):
        if isinstance(search, dict) and search.get("group"):
            searches[search["group"]] = search
    rows = []
    for group, collector, matches_key in _EVIDENCE_GROUPS:
        matches = evidence.get(matches_key) or []
        search = searches.get(group)
        if search:
            # One row per publisher actually collected, so the
            # screen names the exact website and domain; when
            # nothing was collected, one honest searched row lists
            # the domains that were actually searched.
            if matches:
                by_publisher: dict[str, list[dict]] = {}
                for match in matches:
                    if isinstance(match, dict):
                        by_publisher.setdefault(
                            _safe(match.get("publisher")
                                  or match.get("source"), 80)
                            or "Unknown publisher", []).append(match)
                for publisher, items in by_publisher.items():
                    domains = sorted({_safe(i.get("domain"), 80)
                                      or _host(i.get("url", ""))
                                      for i in items} - {""})
                    rows.append(_row(
                        collector, publisher, domains, "collected",
                        items, via=search.get("via")))
            else:
                rows.append(_row(
                    collector,
                    search.get("source") or collector,
                    search.get("domains") or [],
                    search.get("status") or "unavailable", [],
                    reason=search.get("reason") or "",
                    via=search.get("via")))
            continue
        # Older/mock payload without search metadata: derive only
        # from what the payload itself proves.
        state = _safe(evidence.get("state"), 40)
        if matches:
            by_publisher = {}
            for match in matches:
                if isinstance(match, dict):
                    by_publisher.setdefault(
                        _safe(match.get("publisher")
                              or match.get("source"), 80)
                        or "Unknown publisher", []).append(match)
            for publisher, items in by_publisher.items():
                domains = sorted({_safe(i.get("domain"), 80)
                                  or _host(i.get("url", ""))
                                  for i in items} - {""})
                rows.append(_row(collector, publisher, domains,
                                 "collected", items,
                                 via=evidence.get("searched_with")))
        elif state == "not_searched" or language_code == "pa":
            rows.append(_row(
                collector, collector.replace(" Agent", ""), [],
                "skipped", [],
                reason="Skipped for Punjabi text, so Punjabi script "
                       "is not sent to outside search services."))
        elif not evidence:
            rows.append(_row(
                collector, collector.replace(" Agent", ""), [],
                "skipped", [],
                reason="Live evidence search was not run in this "
                       "check."))
        elif state == "unavailable":
            rows.append(_row(
                collector, collector.replace(" Agent", ""), [],
                "unavailable", [],
                reason=_safe(evidence.get("summary")
                             or "Evidence search unavailable.", 300)))
        else:
            rows.append(_row(
                collector, collector.replace(" Agent", ""), [],
                "searched_nothing_relevant", [],
                reason="Searched; no relevant matching report was "
                       "collected.",
                via=evidence.get("searched_with")))
    return rows


def _knowledge_rows(knowledge: dict | None,
                    language_code: str) -> list[dict]:
    knowledge = knowledge if isinstance(knowledge, dict) else {}
    items_by_source: dict[str, list[dict]] = {}
    for item in knowledge.get("items") or []:
        if isinstance(item, dict):
            items_by_source.setdefault(
                _safe(item.get("source")
                      or item.get("publisher"), 80), []).append(item)
    statuses = {}
    for entry in knowledge.get("source_statuses") or []:
        if isinstance(entry, dict) and entry.get("source"):
            statuses[_safe(entry["source"], 80)] = entry
    checked = {_safe(x, 80)
               for x in knowledge.get("sources_checked") or []}
    overall_status = _safe(knowledge.get("status"), 40)
    rows = []
    for name, domains in KNOWLEDGE_WEBSITES:
        items = items_by_source.get(name, [])
        entry = statuses.get(name)
        if entry:
            rows.append(_row(
                "Knowledge Sources Agent", name,
                entry.get("domains") or domains,
                entry.get("status") or "unavailable", items,
                reason=entry.get("reason") or ""))
        elif items:
            rows.append(_row("Knowledge Sources Agent", name, domains,
                             "collected", items))
        elif language_code == "pa":
            rows.append(_row(
                "Knowledge Sources Agent", name, domains, "skipped",
                [], reason="Skipped for Punjabi text, so Punjabi "
                           "script is not sent to outside services."))
        elif name in checked and overall_status == "unavailable":
            rows.append(_row(
                "Knowledge Sources Agent", name, domains,
                "unavailable", [],
                reason=_safe(knowledge.get("message")
                             or "Knowledge source collection was "
                                "unavailable.", 300)))
        elif name in checked:
            rows.append(_row(
                "Knowledge Sources Agent", name, domains,
                "searched_nothing_relevant", [],
                reason="Searched; no relevant background item was "
                       "collected from this website."))
        elif not knowledge:
            rows.append(_row(
                "Knowledge Sources Agent", name, domains, "skipped",
                [], reason="Knowledge source collection was not run "
                           "in this check."))
        else:
            rows.append(_row(
                "Knowledge Sources Agent", name, domains, "skipped",
                [], reason=_safe(knowledge.get("message")
                                 or "Not searched in this check.",
                                 300)))
    return rows


def build_collection_log(*, ml_result: dict | None,
                         transformer: dict | None,
                         evidence: dict | None,
                         knowledge: dict | None,
                         dataset_record: dict | None = None) -> dict:
    """Stable collection_log for combined/final answer/job status."""
    ml = ml_result if isinstance(ml_result, dict) else {}
    language = ml.get("language") or {}
    if isinstance(language, str):
        language = {"name": language}
    language_code = _safe(ml.get("language_code")
                          or language.get("code") or "en", 10)
    rows = (
        _local_rows(ml, transformer or {}, dataset_record)
        + _evidence_rows(evidence, language_code)
        + _knowledge_rows(knowledge, language_code))
    summary = {status: sum(1 for r in rows if r["status"] == status)
               for status in STATUS_LABELS}
    return {
        "title": "Where data was collected",
        "note": ("Only sources actually searched or read in this "
                 "run are listed, with their real status. Local "
                 "model/dataset rows are read from this server, "
                 "not from a website. Copied reports count once."),
        "summary": summary,
        "total_items_found": sum(r["items_found"] for r in rows),
        "rows": rows,
    }
