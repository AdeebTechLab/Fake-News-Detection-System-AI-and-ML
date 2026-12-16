"""Transparent source-domain signal for link checks.

The text model judges writing style only.  For a pasted *link* we also
know which website published it, and that is useful context a human
reader would use.  This module reports it openly — it never changes
the model's probabilities, so a known outlet publishing a false story
can still be flagged by the text, and an unknown site is not punished
just for being unknown.
"""

from __future__ import annotations

import urllib.parse

# Established outlets with editorial standards, matched on the domain
# (subdomains included).  This is a small hand-kept list, not a rating
# service; absence means "unknown", not "untrustworthy".
KNOWN_OUTLETS = {
    "dawn.com": "Dawn",
    "geo.tv": "Geo News",
    "arynews.tv": "ARY News",
    "tribune.com.pk": "Express Tribune",
    "brecorder.com": "Business Recorder",
    "thenews.com.pk": "The News International",
    "dailytimes.com.pk": "Daily Times",
    "nation.com.pk": "The Nation",
    "samaa.tv": "Samaa TV",
    "bbc.com": "BBC News",
    "bbc.co.uk": "BBC News",
    "reuters.com": "Reuters",
    "apnews.com": "Associated Press",
    "aljazeera.com": "Al Jazeera",
    "sochfactcheck.com": "Soch Fact Check",
}


def source_trust(url: str) -> dict:
    """Return {domain, known_outlet, label, note} for a checked link."""
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host.endswith(".gov.pk") or host == "gov.pk":
        return {
            "domain": host,
            "known_outlet": "Official government website",
            "label": f"Official source: {host}",
            "note": (
                f"This link is from {host}, an official government "
                "website. That is shown as context only — the verdict "
                "above still comes from the article text, and "
                "official pages can be outdated or incomplete."
            ),
        }
    for domain, name in KNOWN_OUTLETS.items():
        if host == domain or host.endswith("." + domain):
            return {
                "domain": host,
                "known_outlet": name,
                "label": f"Established outlet: {name}",
                "note": (
                    f"This link is from {name} ({host}), an established "
                    "news outlet. That is shown as context only — the "
                    "verdict above still comes from the article text, "
                    "and even established outlets can publish errors."
                ),
            }
    return {
        "domain": host,
        "known_outlet": None,
        "label": "Source not in known-outlet list",
        "note": (
            f"{host or 'This source'} is not in SignalLens' small list "
            "of established outlets. That does not make it fake — judge "
            "the text result and verify big claims with a trusted outlet."
        ),
    }
