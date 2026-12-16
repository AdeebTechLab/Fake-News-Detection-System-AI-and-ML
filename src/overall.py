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

The first thing on screen is one large word — REAL NEWS, FAKE NEWS
or UNCERTAIN — VERIFY (``display_verdict``).  Evidence decides it
where evidence exists; a confident ML-only result may show REAL/FAKE
but is labelled as a writing-style result with evidence not
confirmed, and short or below-65% inputs stay UNCERTAIN.
"""

from __future__ import annotations


DISPLAY_REAL = "REAL NEWS"
DISPLAY_FAKE = "FAKE NEWS"
DISPLAY_UNCERTAIN = "UNCERTAIN \u2014 VERIFY"
STYLE_ONLY_BASIS = "ML writing-style result \u2014 evidence not confirmed"


def _percents(result: dict | None) -> tuple:
    probabilities = (result or {}).get("probabilities") or {}
    def pct(key):
        value = probabilities.get(key)
        return (round(float(value) * 100, 1)
                if isinstance(value, (int, float)) else None)
    return pct("real"), pct("fake")


def display_verdict_for(overall: dict | None,
                        result: dict | None = None,
                        final_answer: dict | None = None) -> dict:
    """Map evidence/final-answer state to the big first word.

    Supported evidence -> REAL NEWS; debunked/contradicted ->
    FAKE NEWS; one source, mixed, missing, short or low-confidence
    -> UNCERTAIN \u2014 VERIFY.  Missing evidence is never fake.
    A completed CrewAI final answer (SUPPORTED / CONTRADICTED /
    anything else) takes precedence in the combined panel.
    """
    overall = overall if isinstance(overall, dict) else {}
    real_percent, fake_percent = _percents(result)
    if real_percent is None and result:
        real_percent = result.get("real_percent")
        fake_percent = result.get("fake_percent")
    status = overall.get("status")
    final_status = ""
    if isinstance(final_answer, dict):
        final_status = str(final_answer.get("verdict")
                           or final_answer.get("status") or "").upper()
    if final_status == "SUPPORTED" or (
            not final_status and status == "supported"):
        word, kind = DISPLAY_REAL, "real"
        basis = "Evidence first \u2014 matching independent reports found"
    elif final_status == "CONTRADICTED" or (
            not final_status and status == "contradicted"):
        word, kind = DISPLAY_FAKE, "fake"
        basis = "Evidence first \u2014 fact-check contradicts this claim"
    elif final_status or status != "style_only":
        word, kind = DISPLAY_UNCERTAIN, "uncertain"
        basis = ("Evidence first \u2014 not enough matching evidence "
                 "to call it real or fake")
    elif (result or {}).get("verdict_status") == "confident" and \
            (result or {}).get("leaning") in {"REAL", "FAKE"}:
        kind = "real" if result["leaning"] == "REAL" else "fake"
        word = DISPLAY_REAL if kind == "real" else DISPLAY_FAKE
        basis = STYLE_ONLY_BASIS
    else:
        word, kind = DISPLAY_UNCERTAIN, "uncertain"
        basis = STYLE_ONLY_BASIS
    return {
        "word": word,
        "kind": kind,
        "basis": basis,
        "real_percent": real_percent,
        "fake_percent": fake_percent,
        "reason_headline": overall.get("headline"),
        "reason": overall.get("detail"),
    }


def _with_display(overall: dict, result: dict) -> dict:
    overall["display_verdict"] = display_verdict_for(overall, result)
    return overall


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
        return _with_display({
            "status": "style_only",
            "headline": "Writing-style check only",
            "detail": ("No live evidence check was run for this result, "
                       "so treat the style score below as unverified. "
                       + _style_note(result)),
            "evidence_state": None,
        }, result)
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
        return _with_display({"status": "supported",
                "headline": "Evidence supports this claim",
                "detail": detail, "evidence_state": state}, result)
    if state in {"supported", "one_trusted"}:
        return _with_display({"status": "partly_supported",
                "headline": "Found on one source — partly supported",
                "detail": ("One matching official/trusted report was "
                           "found. A single source is not final proof. "
                           + _style_note(result)),
                "evidence_state": state}, result)
    if state == "fact_check_found":
        debunks = any(m.get("debunks_claim")
                      for m in evidence.get("factcheck_matches") or [])
        if debunks:
            return _with_display({"status": "contradicted",
                    "headline": "Fact-check warning — claim appears debunked",
                    "detail": ("A fact-check matching this claim uses "
                               "false/misleading wording. Open it below "
                               "before sharing. " + _style_note(result)),
                    "evidence_state": state}, result)
        return _with_display({"status": "fact_check_found",
                "headline": "A fact-check exists on this claim",
                "detail": ("Open the fact-check below to see its "
                           "verdict before deciding. "
                           + _style_note(result)),
                "evidence_state": state}, result)
    if state == "mixed":
        return _with_display({"status": "mixed",
                "headline": "Mixed evidence — read before sharing",
                "detail": ("A fact-check and supporting reports were "
                           "both found; they may be about different "
                           "details. " + _style_note(result)),
                "evidence_state": state}, result)
    if state == "not_found":
        return _with_display({"status": "unverified",
                "headline": "Unverified — no matching report found",
                "detail": ("No matching report was found on the "
                           "official/trusted sources searched. That "
                           "does not prove the claim false. "
                           + _style_note(result)),
                "evidence_state": state}, result)
    return _with_display({"status": "unverified",
            "headline": "Unverified — evidence check unavailable",
            "detail": ("Live evidence could not be checked for this "
                       "result, so do not treat the style score below "
                       "as a final answer. " + _style_note(result)),
            "evidence_state": state}, result)
