# SignalLens Phase 1 — English and Urdu improvement

Phase 1 of the English/Urdu verification plan. It keeps the
TF-IDF + Logistic Regression baseline, keeps live evidence separate
from the ML probability, and never promises 100%.

## What was added

1. **Publisher and publication-date extraction for links**
   (`src/link_extractor.py`)
   - News articles: `og:site_name`, article published/modified meta
     tags, author meta, JSON-LD publisher/author/`datePublished`/
     `dateModified`, and `<time datetime>`; host name is the publisher
     fallback. Dates are normalised to `YYYY-MM-DD`; an unparseable
     page date is reported as missing, never guessed.
   - YouTube: channel as publisher, upload date as publication date.
   - X posts: post date decoded from the post ID.
   - The result source box shows publisher, author, publication date
     and age. MongoDB saved analyses now store the real publisher and
     publication date instead of `null`.

2. **Old news shared as breaking warning** (`src/content_signals.py`)
   - A story published 30+ days ago whose wording says
     breaking/just in/urgent (or the Urdu equivalents) gets an
     explicit warning with the original date and age.
   - Stories a year or more old get an out-of-context warning.
   - A future publication date is flagged for checking.

3. **Short headline / social-media handling**
   - Every check is classified: headline only, short text, social
     post, video transcript, short article or full article.
   - Headline-only, short-text and social-post results are capped at
     **Low** reliability with a plain warning to find the full report.

4. **Misleading-headline signals (deterministic)**
   - Sensational language (English and Urdu), excessive capitals,
     repeated exclamation marks, question headlines, absolute claims
     (always/never/100%), vague unnamed sources, and headline words
     that barely appear in the article body.
   - Labels are always in English letters. Signals are shown beside
     the result and **do not change the ML probability** — a
     sensational headline can still be true.

5. **English/Urdu real-world test record**
   - Starter cases: `data/real_world_cases.json` (genuine-style,
     false-style, short headline, misleading headline and
     old-as-breaking cases in English and Urdu). These are labelled
     style/signal cases, not claims that the events happened.
   - Run: `python -m src.evaluate_real_world`
   - Output: `reports/real_world_test_record.csv` and `.json` with
     input language/type, expected verdict, prediction, confidence,
     reliability, headline signals, publication date/age,
     evidence state/sources and correctness.
   - Evidence is honestly recorded as `not_searched` in this offline
     run — no source links are invented.

## Adding real test cases

Add a case to `data/real_world_cases.json` only when you have:

- the real article/claim text,
- a real `source_url` (publisher or fact-checker),
- its real `published_at` date, and
- an `expected_verdict` taken from that source
  (`REAL`, `FAKE`, or `ANY` for signal-only cases).

Test genuine current news, verified false claims, misleading
headlines, old news presented as new, partly true claims, conflicting
evidence, short social posts and YouTube transcripts separately in
English and Urdu. Roman Urdu stays separate/refused until properly
labelled Roman Urdu training data exists.

## Honest limits

- Headline signals are writing patterns, not fact-checks.
- Publication dates come from the page itself; a page can give a
  wrong or updated date, and many pages give none.
- The starter test record is small; its score is not a real-world
  accuracy claim. Grow it with sourced cases before quoting it.
- Missing evidence search results never mean a claim is false.
