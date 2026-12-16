"""Overall presentation: evidence first, style score second.

The TF-IDF probability is a writing-pattern opinion.  On short
announcements it can be extreme and wrong (a 58-word government
scheme summary scored 92% fake-style while trusted outlets reported
the same scheme).  This module builds the one headline the reader
sees first from the retrieved evidence, without ever changing the
ML probability underneath:

* supported evidence  -> "Evidence supports this claim"
* a debunking fact-check -> "Fact-check warning"
* mixed / not found / unavailable -> plainly unverified

Missing evidence is never presented as fake, and nothing here
promises 100% — supported means matching reports were found.
"""

from __future__ import annotations


def _style_note(result: dict) -> str:
    leaning = (result.get("leaning") or "").lower()
    reliability = result.get("reliability") or ""
    note = f"The writing-style model leaned {leaning}"
    if reliability:
        note += f" with {reliability.lower()} reliability on this input"
    return note + "; that score judges wording patterns, not facts."


def build_overall(result: dict, evidence: dict | None) -> dict:
    """Headline assessment shown above the writing-style verdict."""
    if not evidence:
        return {
            "status": "style_only",
            "headline": "Writing-style check only",
            "detail": ("No live evidence check was run for this result, "
                       "so treat the style score below as unverified. "
                       + _style_note(result)),
            "evidence_state": None,
        }
    state = evidence.get("state") or "unavailable"
    independent = evidence.get("independent_source_count")
    if independent is None:
        groups = evidence.get("source_groups") or {}
        independent = groups.get("independent_sources", 0)
    disagrees = result.get("leaning") == "FAKE"

    if state == "supported" and independent >= 2:
        detail = (f"Matching reports were found from {independent} "
                  "independent official/trusted sources on different "
                  "websites; copied reports were counted once. ")
        if disagrees:
            detail += ("The writing-style model disagreed — short "
                       "announcements often read fake-style to a model "
                       "trained on full articles, so the evidence "
                       "check below is the part to trust here. ")
        detail += ("Supported is not a guarantee every detail is "
                   "right; open a source below to confirm.")
        return {"status": "supported",
                "headline": "Evidence supports this claim",
                "detail": detail, "evidence_state": state}
    if state in {"supported", "one_trusted"}:
        return {"status": "partly_supported",
                "headline": "Found on one source — partly supported",
                "detail": ("One matching official/trusted report was "
                           "found. A single source is not final proof. "
                           + _style_note(result)),
                "evidence_state": state}
    if state == "fact_check_found":
        debunks = any(m.get("debunks_claim")
                      for m in evidence.get("factcheck_matches") or [])
        if debunks:
            return {"status": "contradicted",
                    "headline": "Fact-check warning — claim appears debunked",
                    "detail": ("A fact-check matching this claim uses "
                               "false/misleading wording. Open it below "
                               "before sharing. " + _style_note(result)),
                    "evidence_state": state}
        return {"status": "fact_check_found",
                "headline": "A fact-check exists on this claim",
                "detail": ("Open the fact-check below to see its "
                           "verdict before deciding. "
                           + _style_note(result)),
                "evidence_state": state}
    if state == "mixed":
        return {"status": "mixed",
                "headline": "Mixed evidence — read before sharing",
                "detail": ("A fact-check and supporting reports were "
                           "both found; they may be about different "
                           "details. " + _style_note(result)),
                "evidence_state": state}
    if state == "not_found":
        return {"status": "unverified",
                "headline": "Unverified — no matching report found",
                "detail": ("No matching report was found on the "
                           "official/trusted sources searched. That "
                           "does not prove the claim false. "
                           + _style_note(result)),
                "evidence_state": state}
    return {"status": "unverified",
            "headline": "Unverified — evidence check unavailable",
            "detail": ("Live evidence could not be checked for this "
                       "result, so do not treat the style score below "
                       "as a final answer. " + _style_note(result)),
            "evidence_state": state}
