# SignalLens Phase 4 — Claim-by-Claim Verification

Phase 4 checks individual factual claims separately instead of giving
only one verdict for the whole article. It sits beside the ML
writing-style verdict and the live evidence check; none of the three
is blended into another, and none promises 100%.

## How it works

1. **Deterministic extraction (English + Urdu).** The headline and
   body sentences are split into factual claims. Pure-opinion and
   question sentences are dropped. Each claim keeps its names,
   organisations, locations, dates and numbers.
2. **Per-claim evidence search.** Each claim (at most 4 by default,
   hard cap 6) is searched with the existing official-website /
   trusted-outlet /
   fact-check live search, sequentially, reusing its 10-minute cache.
   No new search provider, no API key.
3. **Syndication grouping.** Near-identical official/trusted reports (copied
   wire copy) share one syndication group and count once.
   Independence is counted by group, not outlet name.
4. **Fact-check verdict reading.** A fact-check is read by its own
   verdict wording: false, misleading, partly true, out of context,
   or true. Only strong matches drive a status.
5. **Old-news context.** For links, the publisher publication date
   and breaking wording from Phase 1 feed the OUT OF CONTEXT status.

## Statuses

| Status | Meaning |
|---|---|
| SUPPORTED | Two independent official/trusted reports on different websites (copies counted once), or a supporting fact-check plus an official/trusted report |
| CONTRADICTED | A matching fact-check gives a false/debunked verdict |
| PARTLY SUPPORTED | One independent official/trusted report, or a partly-true fact-check |
| MISLEADING | A matching fact-check calls the claim misleading |
| OUT OF CONTEXT | Old material shared as new / out of context |
| MIXED EVIDENCE | Supporting and contradicting evidence both found |
| UNVERIFIED | No matching report found — **not** proof of fake |
| VERIFICATION UNAVAILABLE | Live search could not run |

One report is never proof. Missing evidence never means fake.

## Strict fact-checking editor rules

Claim verification and CrewAI Deep Check follow the same rules:

1. Verify each claim using **only** the provided/retrieved search
   evidence. Never guess or invent facts, dates, or source links.
2. Writing style is separate from factual truth: calm text can
   still be false, and emotional text can still be true. The ML
   verdict and the tone of the text are never used as evidence.
3. Missing evidence is **UNVERIFIED**, never CONTRADICTED or FAKE.
4. One single news source alone is not final proof. A claim backed
   by only one source is at most PARTLY SUPPORTED and says so
   plainly (`single_source` / `single_source_note`).
5. Dates are checked carefully: an old event presented as new is
   **OUT OF CONTEXT**, even if official/trusted outlets reported it at the
   time, and agents cannot upgrade it.

## API

- `POST /api/predict` and `POST /api/predict-url` now include
  `claim_verification` beside `evidence`. Send `"claims": false`
  (or `"evidence": false`) to skip it.
- `POST /api/verify-claims` with `{"headline": "...", "text": "..."}`
  returns only the claim report (rate-limited, 30 per 10 minutes).
- Each claim carries the strict-editor JSON fields `claim` (exact
  claim text), `entities_dates_numbers`, `status`, `reason`
  (1-2 plain sentences), `supporting_sources` and
  `contradicting_sources` (URLs only from retrieved evidence),
  plus `single_source` / `single_source_note`. Phase 4 fields
  (`claim_id`, `text`, `language`, `entities`,
  `publication_context`, `explanation`,
  `independent_source_count`, `supporting_evidence` /
  `contradicting_evidence` / `factcheck_evidence` with publisher,
  title, URL, publication date and retrieval time) are kept.

## MongoDB and CrewAI

- With MongoDB on, each extracted claim is saved to `claims`, its
  sources to `evidence` (linked by claim), and the overall claim
  status to `verification_results`. Full text is still not stored
  by default.
- CrewAI Deep Check reuses the deterministic claims and their
  retrieved URLs in its context. Agents get the same strict-editor
  rules in their prompts, return the same per-claim JSON fields,
  and server-side guards strip invented URLs, downgrade one-source
  SUPPORTED to PARTLY SUPPORTED, force missing-evidence claims to
  UNVERIFIED, and block upgrading OUT OF CONTEXT material.

## Language limits

- English and Urdu claims are extracted and searched (Urdu in Urdu
  script). Roman Urdu is still refused upstream.
- Punjabi is not claim-searched and its script is never extracted
  or shown by this layer; only the writing-style result is shown.
- Hindi remains fully removed.

## Settings (environment, optional)

```powershell
$env:SIGNALLENS_MAX_CLAIMS = "4"   # 1-6, default 4
# $env:SIGNALLENS_CLAIMS = "0"     # switch claim verification off
```

## Honest limits

- Extraction is rule-based: sarcasm, implied claims and claims split
  across sentences can be missed or merged.
- Evidence relevance is keyword/name based (no NLI yet — Phase 8),
  so a matching report can still be about a different detail.
  Always open the source links.
- Syndication grouping uses title similarity; lightly rewritten
  copies may still count as independent.
- More claims searched means a slower check. The cap and cache keep
  search load respectful; HTTP 429 from a search index degrades to
  VERIFICATION UNAVAILABLE for that claim, never a crash.
