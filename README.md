# SignalLens — Fake News Detection System

A real-world NLP and machine-learning web application that analyses a news
headline or full article in **English, Urdu or Punjabi**
and classifies it as **Real News**, **Fake News**, or **Uncertain — verify**
when the score is too close to call, with a confidence score, a probability
breakdown, and the strongest words that influenced the model's decision.
The language is detected automatically from the script.

Built with **Python, Flask, scikit-learn, NLTK, Pandas and TF-IDF**.

![SignalLens home page](screenshots/home.png)

![SignalLens analysis result](screenshots/result.png)

![SignalLens link checking — YouTube transcript extracted automatically](screenshots/link-check.png)

---

## 1. Project overview

| Item | Detail |
|---|---|
| Task | Binary text classification (Real vs Fake news) |
| Dataset | Public Fake and Real News dataset (c. 2016) + recent Pakistani/BBC real articles + verified-false claims from Soch Fact Check + capped Hugging Face `GonzaloA/fake_news` sample |
| Articles used | 15,895 English items (6,306 legacy + 640 current real + 1,065 verified-false claims + 7,884 Hugging Face sample) |
| Preprocessing | Lowercase, URL/HTML/punctuation removal, tokenisation, English stop-word removal, Porter stemming |
| Feature extraction | TF-IDF, unigrams + bigrams, 30,000 features |
| Models compared | Logistic Regression, Multinomial Naive Bayes, Random Forest |
| Selected model | **Logistic Regression** |
| Held-out accuracy | **96.2%** on 157 unseen current real articles; **98.1%** on 266 newest verified-false claims; 91.6% on the legacy test split |
| Frontend / backend | Flask + HTML/CSS/JavaScript (no build step) |
| Live evidence | Official government/institution websites first, then trusted outlets on different websites + fact-checkers (Google/Bing News RSS, no API key); copied reports deduplicated and counted once; reported separately from the ML verdict |
| CrewAI Deep Check (optional) | Twelve specialist agents (extraction, dataset & model, claims, official sources, trusted websites, fact-checks, dates, contradictions, knowledge sources — Wikipedia, IMF, Pakpedia, Urdu Wikipedia, HEC National Digital Library, UrduPoint, ELIB.PK background — final editor) work together and produce **one final answer**; needs CrewAI + Gemini and/or Groq key (Gemini first, Groq fallback), normal check needs neither |
| MongoDB history (optional) | Saved analyses/predictions/evidence/feedback via PyMongo; app runs without it, full text not stored by default |
| Phase 1 English/Urdu | Publisher/publication-date extraction, old-news-as-breaking warning, short headline/social handling, misleading-headline signals, English/Urdu real-world test record (`PHASE1_GUIDE.md`) |
| Phase 2 stabilisation | Per-IP Fast Check rate limits (429 + Retry-After), strict CSP/security headers, structured content-free logging, strict input typing, calibration measurement (Brier/ECE) and a frozen future-news test scaffold (`PHASE2_GUIDE.md`) |
| Phase 4 claim verification | Deterministic English/Urdu claim extraction, per-claim evidence search, syndication grouping, fact-check verdict reading, 8 claim statuses (`PHASE4_GUIDE.md`) |
| Model files | `models/model.pkl`, `models/vectorizer.pkl`, `models/metrics.json` |

> **Honest scope:** the model learns writing-style patterns from labelled
> articles. It is a screening aid, not a fact-checker — a well-written false
> story can still score as real. The live evidence check (below) adds what
> trusted outlets and fact-checkers have published about the claim, but
> **no model or dataset can promise 100% on new news**; anyone claiming
> that is showing an easy test set, not real life.

## 2. Features

- Paste a headline, a full article, or both, then press **Check News**
- **Or paste a link** (Paste link tab): a YouTube video link (title +
  English/Urdu/Punjabi transcript extracted automatically), an X post link (post text
  via X's public oEmbed), or a news-article link (headline + article
  text extracted from the page). The result shows exactly what was
  extracted, how many words, and any limitation. YouTube extraction
  tries manual English/Urdu/Punjabi captions, then original-language
  automatic captions, in json3/vtt/srv formats; machine-translated
  caption tracks are skipped (checking a translation with the wrong
  language model is meaningless). If captions are missing, too short
  or rate-limited (HTTP 429), the title + description are checked
  instead and the result says so. Private, age-restricted,
  members-only, region-blocked or bot-blocked videos fail with a
  clear message — SignalLens never bypasses YouTube protections
  (no cookies, no sign-in) — asking for manual transcript text
  instead of a silent wrong answer. Private/local-network URLs are blocked (SSRF
  protection), and links with too little text (<25 words) are refused
  rather than given a meaningless verdict
- Verdict (**Real News / Fake News / Uncertain — verify** below 65% confidence) with confidence percentage and ring
- **Current-news English model:** also trained on recent articles from
  Dawn, Geo News, ARY News, Express Tribune, Business Recorder, Daily
  Times and BBC, plus verified-false claim text from Soch Fact Check,
  so today's Pakistani news is judged in its own style
- **Live evidence check (new):** every result also searches live news
  indexes (Google News RSS, Bing News RSS fallback — no API key) for the
  claim's key names/numbers on established outlets (Dawn, Geo, ARY,
  Express Tribune, BBC, Reuters, AP…) and fact-checkers (Soch, AFP, Geo,
  Reuters, AP). It reports its own verdict — *Supported by trusted
  outlets / Fact-check found / Mixed / Not found / Search unavailable* —
  with linked source cards, **separate from and never blended into** the
  ML probability. Generic-word matches are rejected (a match needs the
  story's names/numbers), ordinary Geo/Reuters news is never labelled a
  fact-check, and a debunk only headlines on a strong match. Punjabi
  text is not evidence-searched; Urdu claims are searched in Urdu script
- **Source context for links:** if the link is from an established
  outlet, the result says so openly. It never changes the model's
  score — an established outlet can still publish errors, and an
  unknown site is not punished for being unknown
- Real vs Fake probability bars and a plain-language risk level
- **Explainability:** the stemmed words that pushed the decision most,
  colour-coded by direction
- Reliability rating that drops for short or uncertain inputs, with warnings
- One-click real-style and fake-style example articles
- Word/character counter, input validation, copy-result summary
- Recent-check history kept in the visitor's browser, plus optional
  **MongoDB saved history** (metadata + evidence links only, full text
  not stored by default, 90-day TTL) with Real/Fake/Uncertain feedback
  buttons — see `MONGODB_GUIDE.md`
- **Phase 1 English/Urdu signals:** link results show publisher,
  author, publication date and age (article meta/JSON-LD, YouTube
  upload date, X post date); old stories shared with breaking wording
  get an explicit warning; headline-only/short/social inputs are
  labelled and capped at Low reliability; deterministic
  misleading-headline patterns (sensational English/Urdu language,
  capitals, exclamation, question/absolute/vague-source headlines,
  headline/body mismatch) are shown beside the result without
  changing the ML probability. An English/Urdu real-world test
  record (`python -m src.evaluate_real_world`) writes per-case
  expected/prediction/confidence/evidence/correct rows — see
  `PHASE1_GUIDE.md`
- **Phase 2 stabilisation:** per-IP rate limits on `/api/predict`
  (60/10 min) and `/api/predict-url` (30/10 min) with clear 429 JSON,
  strict Content-Security-Policy and security headers (HSTS on HTTPS
  only), structured JSON request logs that never contain submitted
  text/URLs/secrets, strict input typing, and measured confidence
  calibration — English current-news holdout Brier 0.0365 / ECE
  0.0893, Urdu Brier 0.1026 / ECE 0.0711 (`reports/calibration.json`,
  candidate models on unseen holdouts; calibration is measured, not
  applied). A frozen future-news test scaffold
  (`data/future_news_test.json`, cases after 2026-12-15, never
  trained on) ships empty until real sourced cases are added — see
  `PHASE2_GUIDE.md`
- **Phase 4 claim-by-claim verification:** English/Urdu text is split
  into individual factual claims (names, organisations, locations,
  dates, numbers kept; opinion/question sentences dropped), each
  claim is searched separately on trusted outlets and fact-checkers,
  copied/syndicated reports count once, and each claim gets its own
  status — SUPPORTED / CONTRADICTED / PARTLY SUPPORTED / MISLEADING /
  OUT OF CONTEXT / MIXED EVIDENCE / UNVERIFIED / VERIFICATION
  UNAVAILABLE — with supporting and contradicting source links
  (publisher, date, URL). One report is not proof, missing evidence
  never means fake, and fact-checks are read by their own verdict
  wording. Strict-editor rules apply in both the deterministic
  layer and CrewAI Deep Check: only retrieved evidence counts,
  writing style is separate from factual truth (calm text can be
  false, emotional text can be true), missing evidence is
  UNVERIFIED never fake, one source alone is at most PARTLY
  SUPPORTED with a plain note, and an old event presented as new
  is OUT OF CONTEXT. Each claim returns `claim`,
  `entities_dates_numbers`, `status`, `reason` (1-2 sentences),
  `supporting_sources` and `contradicting_sources` (retrieved
  URLs only). Also at `POST /api/verify-claims`; send
  `"claims": false` to skip. Punjabi is not claim-searched — see
  `PHASE4_GUIDE.md`
- Model performance section rendered from the real evaluation metrics
- JSON API (`/api/predict`, `/api/predict-url`, `/api/health`, `/api/model`) for integration
- Fully responsive UI, keyboard-accessible, no external fonts or CDNs

## 3. How it works

```text
Headline + article
        │
        ▼
Text cleaning ── lowercase · remove URLs/HTML/punctuation · tokenise
        │        remove stop words · Porter stemming
        ▼
TF-IDF vectorizer ── unigrams + bigrams, 30,000 weighted features
        │
        ▼
Logistic Regression ── probability for REAL and for FAKE
        │
        ▼
Verdict + confidence + risk level + top word signals
        │
        ▼  (separate, never blended)
Live evidence search ── claim key terms → trusted outlets + fact-checkers
        │                (Google/Bing News RSS, relevance-scored, cached)
        ▼
Evidence verdict + linked source cards
```

The **same** `clean_text()` function (`src/preprocessing.py`) is used in
training and in the live app. That train/serve consistency is essential —
if the two paths cleaned text differently, the TF-IDF vocabulary would not
match prediction-time words and accuracy would silently collapse.

## 4. Model training and evaluation

Evaluation protocol (designed to avoid data leakage):

1. Legacy data: stratified 80/20 split — 5,044 training / 1,262 held-out
   test articles. TF-IDF is fitted on the **training split only** and
   all three classifiers are scored on the unseen test split.
2. Current data: a candidate Logistic Regression is trained on the
   legacy training split plus 75% of the current items (current real
   articles sample-weighted ×2, fake claims ×0.75) and scored on what
   it never saw — 25% of the current real articles, held out per
   outlet, and the **newest 25% of the fake claims** (a time split).
   The legacy-only model is scored on the same holdout as a baseline.
3. The shipped model is refit on all labelled data (legacy + current +
   capped Hugging Face sample);
   reported scores remain the held-out results.

### Current-news results (the reason for this update)

The 2016-only model called most of today's real Pakistani articles
fake. On the unseen current holdout:

| Model | Current real articles correct (157) | Newest fake claims correct (266) |
|---|---:|---:|
| Legacy-only (c. 2016 data) | 21.0% | 97.0% |
| Updated (legacy + current) | 93.0% | 98.5% |
| **Updated + Hugging Face sample** | **96.2%** | **98.1%** |

Per outlet, the Hugging Face update scored Dawn 100% (27), ARY News
100% (19), Business Recorder 100% (22), Express Tribune 98.3% (58),
BBC News 87.5% (8) and Geo News 81.0% (21) on held-out articles. It
scored 91.6% on the legacy test split (the extra old US data trades a
little legacy accuracy for better current-news accuracy). The HF part
is a capped balanced sample (7,884 of 32,469 train+validation rows,
sample weight 0.15, Reuters source token stripped, overlapping titles
removed, HF test split unused); its dataset card states no licence, so
raw files are cached locally under `data/raw/` and never shipped.
Honest caveat: the fake side of the current holdout is short
verified-false *claims*, not full-length fake articles, so 98.1% is
easier than judging a full fake story
written like today's news. Current-data sources, dates and URLs are
listed in `data/current_data_provenance.json` (article body text is
not redistributed).

### Results on the held-out test set

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---:|---:|---:|---:|
| **Logistic Regression** ✅ | **93.58%** | **93.59%** | **93.58%** | **93.58%** |
| Multinomial Naive Bayes | 90.57% | 90.66% | 90.57% | 90.57% |
| Random Forest | 90.02% | 90.15% | 90.02% | 90.01% |

Logistic Regression confusion matrix (rows = actual, columns = predicted):

|  | Predicted Fake | Predicted Real |
|---|---:|---:|
| **Actual Fake** | 595 | 36 |
| **Actual Real** | 45 | 586 |

Full classification reports for every model are in
`reports/classification_reports.txt`, the comparison table in
`reports/model_comparison.csv`, and the machine-readable model card in
`models/metrics.json` (also served at `/api/model`).

### Why Logistic Regression won

On high-dimensional sparse TF-IDF features, a linear model generalises
better than Random Forest (which must split on individual sparse words)
and, unlike Naive Bayes, it does not assume words are independent.
It is also fast, small (235 KB) and directly explainable through its
coefficients — which is how the UI's word signals are produced.

## 5. Run it locally

Requirements: Python 3.11+ (developed and tested on Python 3.12).

### Windows (PowerShell, recommended after `git pull`)

```powershell
cd F:\Adeeb_lab_Technology\fake-news-detector
git pull
.\run_local.ps1
```

`run_local.ps1` is local-only. It uses Python 3.12 in
`.venv-crew` for CrewAI, creates `.env` from `.env.example` only
when `.env` is missing, never overwrites `.env`, `.venv-crew`, or
`signallens-transformer-output`, installs normal + CrewAI packages
only when imports are missing, chooses a free local port, and
prints the page and `/api/health` URLs. It never installs heavy
transformer/torch packages. If PowerShell blocks scripts, run
`powershell -ExecutionPolicy Bypass -File .\run_local.ps1` once.
Replace placeholder values privately in `.env` with a real Gemini
and/or Groq key and MongoDB URI; Fast Check works without them.

### macOS / Linux

```bash
cd fake-news-detector
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:5000>.

The trained model is already included, so the app runs immediately —
no dataset download and no NLTK corpus download are needed at runtime.

## 6. Retrain the model (optional)

```bash
python -m src.train
```

This downloads the legacy public dataset automatically if
`data/raw/fake_or_real_news.csv` is missing, collects recent labelled
news (public RSS feeds of Dawn, Geo News, ARY News, Express Tribune,
Business Recorder, Daily Times and BBC for REAL; claim text from Soch
Fact Check's public WordPress API for FAKE — see `src/current_data.py`),
retrains, evaluates on the legacy split and the current-news holdout,
and rewrites `models/model.pkl`, `models/vectorizer.pkl`,
`models/metrics.json` and the files in `reports/`. Current article
text is cached in `data/raw/current_news_cache.json` (git-ignored, not
redistributed); run `python -m src.train --refresh-current` to collect
a fresh snapshot from the live feeds.

Legacy dataset source: <https://github.com/joolsa/fake_real_news_dataset>
(the widely used public Fake/Real news release, also on Kaggle).

## 7. API

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"headline": "Central bank holds rates steady",
       "text": "The central bank kept its benchmark rate unchanged on Tuesday..."}'
```

Response (abridged):

```json
{
  "prediction": "REAL",
  "verdict": "Real News",
  "confidence_percent": 94.2,
  "probabilities": {"real": 0.942, "fake": 0.058},
  "risk_level": "Low risk",
  "reliability": "High",
  "top_signals": [{"term": "bank", "direction": "REAL", "weight": 0.21}],
  "model_name": "Logistic Regression",
  "evidence": {
    "state": "supported | fact_check_found | mixed | not_found | unavailable | not_searched",
    "headline": "Supported by trusted outlets",
    "summary": "Matching reports were found on 3 established outlets...",
    "claim": "...", "query_terms": ["..."],
    "trusted_matches": [{"title": "...", "url": "...", "source": "Dawn",
                          "published": "...", "snippet": "...", "relevance": 0.8}],
    "factcheck_matches": [{"title": "...", "source": "Soch Fact Check",
                            "debunks_claim": true, "...": "..."}],
    "searched_with": "Google News"
  }
}
```

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Web interface |
| `/api/predict` | POST | Classify `{"headline", "text"}` + live `evidence` (send `"evidence": false` to skip the search) |
| `/api/predict-url` | POST | Extract + classify `{"url"}` (YouTube / X / news article) + live `evidence` |
| `/api/deep-check` | POST | Optional CrewAI Deep Check for `{"headline", "text"}` or `{"url"}`; synchronous by default, or send `"async": true` for a background job (`202` + `job_id`). Gemini runs first, Groq is the sequential fallback; returns one `final_answer` labelled with the completing provider; agents cite only retrieved links; response and job status carry a `collection_log` (Where data was collected: collector/agent, website, domain, status, items found, real links) |
| `/api/deep-check/<job_id>` | GET | Poll a background Deep Check job: queued/running/completed/failed, then the one final answer. Jobs expire after `SIGNALLENS_DEEP_JOB_TTL_SECONDS` (default 900) |
| `/api/health` | GET | Service/model/storage status for deployment checks |
| `/api/model` | GET | Full model card (dataset, metrics, comparison) |
| `/api/history` | GET | Paginated saved analyses (MongoDB; empty when off; private by default in production) |
| `/api/analysis/<id>` | GET | One saved analysis + prediction/evidence/feedback (same history-privacy guard) |
| `/api/analysis/<id>/feedback` | POST | Save `{"corrected_status": "REAL"}` correction |
| `/api/languages` | GET | Supported languages (English, Urdu, Punjabi) |
| `/api/model-performance` | GET | Held-out metrics per language + calibration summary |

Invalid input (too short, too long, non-JSON, wrong field types)
returns HTTP 400 with a clear `error` message; the UI shows the same
message to the user. Fast Check endpoints are rate-limited per IP
(60 text / 30 link checks per 10 minutes by default): over the limit
returns HTTP 429 with `code: "rate_limited"`, `retry_after_seconds`
and a `Retry-After` header — see `PHASE2_GUIDE.md`.

## 8. Project structure

```text
fake-news-detector/
├── app.py                        # Flask app factory + routes + API
├── requirements.txt              # Pinned runtime dependencies
├── Procfile                      # Production start command (gunicorn)
├── render.yaml                   # Optional Render deployment config
├── src/
│   ├── preprocessing.py          # Cleaning, stemming, text statistics
│   ├── train.py                  # Training + legacy/current evaluation
│   ├── current_data.py           # Recent labelled news collection
│   ├── source_trust.py           # Known-outlet context for link checks
│   ├── evidence.py               # Live trusted-outlet/fact-check search
│   ├── deep_check.py             # Optional CrewAI Deep Check agents
│   ├── deep_jobs.py              # Background Deep Check job store
│   ├── database.py               # Optional MongoDB persistence layer
│   ├── content_signals.py        # Phase 1 date/headline/input signals
│   ├── evaluate_real_world.py    # English/Urdu test-record runner
│   ├── rate_limit.py             # Phase 2 per-IP sliding-window limiter
│   ├── calibration.py            # Brier / ECE / reliability maths
│   ├── evaluate_calibration.py   # Calibration on unseen holdouts
│   ├── future_news.py            # Frozen future-news test scaffold
│   ├── claims.py                 # Phase 4 claim-by-claim verification
│   └── predictor.py              # Model loading, prediction, explanations
├── templates/
│   └── index.html                # Web interface
├── static/
│   ├── css/style.css             # Responsive professional UI
│   └── js/app.js                 # Validation, API calls, result rendering
├── models/
│   ├── model.pkl                 # Trained Logistic Regression model
│   ├── vectorizer.pkl            # Fitted TF-IDF vectorizer
│   └── metrics.json              # Model card + evaluation results
├── reports/
│   ├── model_comparison.csv      # Accuracy/Precision/Recall/F1 table
│   └── classification_reports.txt
├── screenshots/
│   ├── home.png
│   ├── result.png
│   └── link-check.png
├── tests/
│   ├── test_app.py               # API + preprocessing tests
│   └── test_link_extractor.py    # Link parsing / SSRF tests
└── data/raw/                     # Dataset lands here when retraining
```

## 9. Tests

```bash
pip install pytest
python -m pytest -q
```

Covers preprocessing, headline weighting, the home page, the health
endpoint, real-style and fake-style predictions, probability totals,
rejection of short/non-JSON input, YouTube/X/article link parsing and
private-network (SSRF) link blocking, source-trust labelling, the
current-news holdout metrics, and the evidence layer with mocked RSS
(debunk/mixed/supported/not-found states, generic-word rejection,
Geo-news-is-not-a-fact-check, graceful search failure, API opt-out),
CrewAI Deep Check with a mocked crew, and the MongoDB layer with a
fake in-memory Mongo (disabled/down degradation, CRUD, indexes,
pagination, validation/NoSQL-injection rejection, privacy
sanitisation), Phase 1 (date parsing, old-news-as-breaking,
article publisher/date metadata, input-kind classification,
English/Urdu headline signals, short-input reliability cap and the
real-world test record), YouTube caption fallbacks, and Phase 2
(rate-limit 429s, per-IP buckets, strict CSP/HSTS, content-free
structured logging, strict input typing, calibration maths and the
frozen future-news validation), and Phase 4 (English/Urdu claim
extraction, per-claim statuses with mocked evidence, syndication
grouping, fact-check verdict wording, old-news out-of-context,
API opt-out, MongoDB claim records, CrewAI claim reuse).
**161 passed.**

## 10. Deployment

Any host that runs Python works. Production command:

```bash
gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120
```

A ready-made `render.yaml` is included for Render. The model files are
committed with the code, so no training runs during deployment and the
service starts in seconds. Set `FLASK_DEBUG=1` only for local debugging —
never in production.

## 11. Limitations and future work

- **Style, not truth — evidence helps, neither is proof.** The classifier
  detects writing patterns, not facts. The evidence search shows what
  trusted outlets/fact-checkers published, but indexes lag, similar
  headlines can be different details, and "not found" never proves a
  story false. There is no 100% model or dataset for new news.
- **Current-data limits.** English now includes recent Pakistani/BBC
  articles and verified-false claims, but the current fake side is
  short claims, not full fake articles, and the real side is a few
  hundred articles from a handful of outlets collected in December
  2026. It will age again; retrain with `--refresh-current` to update.
  Geo News style was the weakest held-out outlet (76.2%).
- **Spoken transcripts and short social posts** differ from written news
  articles, so YouTube/X link results are less reliable than full-article
  checks; the UI labels the source and extracted word count so this is visible.
- **Short text.** Headline-only checks carry little signal; the UI warns
  and lowers the reliability rating instead of pretending otherwise.
- **Confidence** is a model probability, not a guarantee.

Natural next steps: a larger current fake-article dataset (not just
claims), Roman Urdu / Shahmukhi Punjabi / Saraiki models, transformer
embeddings (e.g. DistilBERT) for comparison, and calibrated
probabilities with a larger validation set.

## 12. Viva quick answers

- **Why TF-IDF?** It weights words by how informative they are: common
  words count less, distinctive words and phrases count more.
- **Why remove stop words and stem?** They carry little topic signal;
  stemming merges word forms (`running`, `runs` → `run`) so the model
  learns one pattern instead of many sparse ones.
- **How did you avoid data leakage?** The test set was held out before
  fitting anything, and TF-IDF was fitted on the training split only.
- **Why is accuracy not 99%?** Because the evaluation is honest: a
  balanced, deduplicated dataset with a clean held-out split. Near-perfect
  scores on this task usually come from leakage (for example, publisher
  names left in the text).
- **How is confidence calculated?** It is the classifier's predicted
  probability for the winning class.
- **How are the word signals calculated?** For Logistic Regression,
  each present word's contribution is `TF-IDF value × coefficient`;
  positive pushes towards Real, negative towards Fake.

---

Prepared by **Muhammad Akhtar** — Python · Flask · scikit-learn · NLTK · TF-IDF


---

## Multilingual models (Urdu, Punjabi)

Added 2026-12-14. One lightweight TF-IDF model per language; the script of
the pasted text or extracted link text decides the route. Retrain with
`python -m src.train_multilingual` (downloads the datasets into
`data/raw/`; raw data is not shipped). Per language: de-duplicated,
stratified 80/20 split, TF-IDF fitted on the training split only,
Logistic Regression vs Multinomial Naive Bayes compared on the held-out
split, winner refit on all data. Scores below are held-out scores.

| Language | Dataset | Stories used | Model picked | Held-out accuracy |
|---|---|---|---|---|
| Urdu | Ax-to-Grind Urdu fake-news dataset | 8,597 (4,482 Real, 4,115 Fake) | Logistic Regression | 86.3% |
| Punjabi | FactDrill vishwas_punjabi claims (FAKE) + BBC Punjabi articles (REAL) | 1,133 (706 Real, 427 Fake) | Logistic Regression | 100.0% |

Hook and Bait Urdu (78,409 items, https://github.com/Sheetal83/Hook-and-Bait-Urdu)
was downloaded and evaluated on 2026-12-15 but **not shipped**: adding
it lowered the frozen Ax-to-Grind held-out accuracy (86.3% → 86.0% at
best in the tried caps/weights; larger shares were worse), because most
items are short headlines and some fake items are translated fact-checks.
Dataset sources: Urdu — Ax-to-Grind (https://github.com/Sheetal83/Ax-to-Grind-Urdu-Dataset);
Punjabi — FactDrill `vishwas_punjabi` viral claims as FAKE
(https://zenodo.org/records/5854856) plus BBC Punjabi articles as REAL
(Hugging Face `punjabi_news_classification`).

**Honest limits.** Read the Punjabi score with care: its
stories came from a small number of sources, so the models may partly
learn source/style shortcuts and the held-out score is likely higher than
real-world performance — the Punjabi set is small and source-mismatched,
so treat it as experimental. Punjabi means **Gurmukhi script only**;
Shahmukhi Punjabi and Saraiki (Arabic script) are not covered and would
be read by the Urdu model, and **Roman Urdu is refused** with a clear
message rather than guessed. Mixed-language text is checked in its
dominant script only, with a warning. Language names and labels on
screen are written in English letters only (ENGLISH / URDU / PUNJABI);
Punjabi checking still works, but its word signals and source text are
not shown on screen, and the pasted Punjabi text is cleared after a check.

**Uncertain verdicts and speeches.** Below 65% top probability the
headline verdict is "Uncertain — verify" (the leaning and probability
bars are still shown), because a 56.8% "Fake News" headline on a real
speech transcript misleads more than it helps. Short inputs
(headline-only, social posts, under 60 words) are also Uncertain with
low reliability whatever the percentage: a 58-word government scheme
announcement once scored 92% fake-style while trusted outlets reported
the same scheme, so the result now leads with an evidence-first
"Overall" headline (supported / partly supported / fact-check warning /
mixed / unverified) above the writing-style score. The ML probability
itself is never changed by the evidence. YouTube transcripts are
spoken words, while every model here learned from written news articles,
so transcript results carry a warning and a lower reliability rating.
Multilingual models do not fix that English speech domain shift; real
accuracy gains there need labelled Pakistani-English and
speech-transcript data plus probability calibration.


Dataset download/train/run guide in easy English: see `DATASET_GUIDE.md`.

**CrewAI Deep Check (optional).** After a normal check, "Run Deep
Check" first collects external reports — official
government/institution websites preferred, then trusted news
outlets on different websites, then fact-checkers — deduplicates
copied/syndicated reports so they count once, and sends the claim
excerpt plus those retrieved links to twelve specialist CrewAI agents
with different jobs: News Extraction, Dataset and Model (selects
the correct language dataset/model record from the shipped metrics
files and reports TF-IDF + transformer pattern scores exactly as
given — never invented dataset results), Claim Extraction,
Official Source, External Website Research, Fact-Checking, Date
and Old News, Contradiction and Mixed Evidence, and a Final Editor
who writes the single final answer. The reader sees that one
answer once — verdict, simple reason, a short claim-by-claim table,
sources used grouped as official / fact-checkers / trusted news
(publisher, source type, website, date, link), and one clearly
labelled model pattern-score line with any TF-IDF/transformer
disagreement stated. Per-agent working notes are internal and are
never shown as separate answers, and no section is repeated.
Agents have no browsing tool and may cite only retrieved URLs;
invented links are stripped server-side, every verdict except
UNVERIFIED needs cited retrieved evidence (a SUPPORTED verdict
citing a debunk is downgraded to MIXED EVIDENCE; copied reports
alone cannot make SUPPORTED), "100% certain" claims are scrubbed,
missing evidence stays UNVERIFIED, and the agent verdict stays
separate from the ML probability. It needs
`pip install -r requirements-crewai.txt` (Python 3.10-3.13 only)
and `GEMINI_API_KEY` and/or `GROQ_API_KEY` in the project `.env`
file (beside `app.py`, exact name `.env`, loaded automatically at
startup; see `.env.example`) or in the environment. Gemini runs
first; on no response/timeout, quota, network/server error,
invalid/unavailable model, or empty/invalid crew output, Groq
reruns the crew sequentially (never in parallel) and the one final
answer names the completing provider. Either provider can run
alone. The browser starts a background job and polls honest
queued/running/completed/failed status, so a long twelve-agent run
does not die at a normal request timeout. Without CrewAI or both
keys, the app runs normally and Deep Check returns setup steps.
Punjabi Deep
Check is disabled so Punjabi script text is never sent outside.
Full guide: `CREWAI_GUIDE.md`.

**MongoDB saved history (optional).** Set `MONGODB_URI` (and
optionally `MONGODB_DATABASE=signallens_db`) in the same project
`.env` file or in the environment and
SignalLens saves analysis metadata, predictions, evidence provenance,
Deep Check reports/agent logs, and user feedback to MongoDB
(collections: `analyses`, `claims`, `evidence`, `predictions`,
`verification_results`, `deep_checks`, `agent_logs`, `feedback`).
Without it — or if MongoDB is down — the app runs exactly as before
and responses carry `"analysis_id": null`. Full submitted text is
**not** stored by default (hash + short headline only;
`SIGNALLENS_STORE_FULL_TEXT=1` opts in), saved analyses expire after
90 days by TTL (`SIGNALLENS_RETENTION_DAYS`), and removed-script text
is stripped before storage. Saved-history reads stay easy locally
but are private by default in production
(`SIGNALLENS_ENV=production`): set a long private
`SIGNALLENS_ADMIN_TOKEN` and send it as the
`X-SignalLens-Admin-Token` header, or explicitly set
`SIGNALLENS_PUBLIC_HISTORY=1` only if everyone may read saved
headlines. Feedback submission still works when reads are private.
The connection string is a secret: env
only, never in code, chat, GitHub, or the ZIP. Full student guide:
`MONGODB_GUIDE.md`.

**Million-parameter transformer experiment (optional, not shipped).**
Dataset rows are not model parameters. A controlled experiment scaffold
(`src/transformer_experiment.py`), optional dependencies
(`requirements-transformer.txt`), guide (`TRANSFORMER_GUIDE.md`) and a
ready-to-run Google Colab notebook (`SignalLens_Transformer_Colab.ipynb`)
were added for `microsoft/mdeberta-v3-base` (about 276M parameters,
English + Urdu). The shipped TF-IDF + Logistic Regression model is
unchanged and remains the production model until a transformer beats it
on the same frozen unseen English and Urdu holdouts. No transformer
weights or raw datasets are shipped in the ZIP, and no accuracy
improvement is claimed before training and same-holdout evaluation.
If a trained Colab output folder is placed locally
(`signallens-transformer-output/` or `models/transformer/`) and the
optional torch/transformers packages are installed, its score joins
Deep Check as an experimental second opinion in `model_scores`
(`src/transformer_inference.py`, local-files-only loading, graceful
unavailable status in `/api/health` and the Deep Check report).
CrewAI agents receive TF-IDF score + official/trusted/fact-check
evidence + deterministic claims + transformer score together, but
both scores are pattern opinions,
never evidence; claim statuses still rest only on retrieved sources
under the strict-editor rules.


## ML + CrewAI together (one click)

Use **Run ML + CrewAI together** on the text tab, link tab, or result
panel. One panel shows: 1) TF-IDF ML result, 2) transformer second
opinion/status, 3) live evidence and claims, 4) CrewAI 12
agents/provider status (Gemini first, Groq fallback), and 5) one
final answer. If CrewAI or a provider key is missing/fails, the ML,
transformer status and evidence still show with the exact CrewAI
blocker and a deterministic evidence-first final answer. Model scores
are pattern opinions, not evidence; missing evidence is UNVERIFIED.
Punjabi ML still runs, but CrewAI is refused for Punjabi so script
text is not sent outside.

### Verdict first, long vertical result

Every result starts with one very large word — **REAL NEWS**,
**FAKE NEWS**, or **UNCERTAIN — VERIFY** — with Real % / Fake %
directly under it, then the evidence reason. Supported evidence
shows REAL NEWS; a debunking fact-check shows FAKE NEWS; one source,
mixed, missing, short, or low-confidence results stay UNCERTAIN —
VERIFY (missing evidence is never fake). A confident ML-only result
is labelled "ML writing-style result — evidence not confirmed".
The result then reads top-to-bottom in one long vertical column
(section navigation + sticky mini verdict bar while scrolling),
with wide horizontal bands inside each section on desktop:
percentage bars, evidence/source rows, claim table, and the
ML | Transformer | Evidence | CrewAI comparison strip. Mobile
stacks everything vertically. The CrewAI final answer is structured
Verdict → Why → Claim check (exact supporting/contradicting source
links and dates) → Sources → Model scores → What is still unknown.
Server-side guards strip invented URLs, scrub certainty claims,
downgrade unsupported verdicts, keep one source at PARTLY
SUPPORTED, force deterministic OUT OF CONTEXT, and keep missing
evidence UNVERIFIED. No answer is perfect or 100%.
