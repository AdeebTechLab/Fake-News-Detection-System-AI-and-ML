# SignalLens — Fake News Detection and Evidence Verification System

SignalLens checks a news headline, a full article, or a news link and
shows one clear result first: **REAL NEWS**, **FAKE NEWS**, or
**UNCERTAIN — VERIFY**. Under that verdict it shows the Real % and
Fake %, the evidence reason, and then the full detail — model scores,
live sources, claim-by-claim checking, and where every piece of data
was collected.

It works in **English, Urdu, and Punjabi**. The language is detected
from the script of the text. SignalLens combines a machine-learning
model, live evidence search, and an optional 12-agent CrewAI Deep
Check. The ML model judges writing style; the evidence layer checks
what official websites, fact-checkers, and trusted news outlets have
actually published. Those two answers are kept separate and are never
blended into one number.

> **Honest scope:** no fake-news system can promise 100% correctness
> on new news. SignalLens shows its measured test scores, links its
> sources, and says **Unverified** when evidence is missing. Missing
> evidence is never called fake.

![SignalLens home page](screenshots/home.png)

![SignalLens analysis result](screenshots/result.png)

---

## Key features

- **Verdict first.** Every result starts with one large word —
  REAL NEWS, FAKE NEWS, or UNCERTAIN — VERIFY — with Real % / Fake %
  directly under it. Supported evidence shows REAL NEWS, a debunking
  fact-check shows FAKE NEWS, and one source, mixed evidence, missing
  evidence, short text, or low confidence stays UNCERTAIN — VERIFY.
  A confident ML-only result is labelled
  "ML writing-style result — evidence not confirmed".
- **Three languages.** English, Urdu, and Punjabi, each with its own
  TF-IDF + Logistic Regression model. Language names on screen are
  written in English letters only. Roman Urdu is refused with a clear
  message instead of being guessed.
- **ML writing-style model.** TF-IDF (unigrams + bigrams) with
  Logistic Regression, trained per language. The result shows the
  probability split, a confidence/risk level, reliability, and the
  words that pushed the decision most.
- **Transformer second opinion (optional, local).** A locally trained
  `microsoft/mdeberta-v3-base` model can join the result as a second
  pattern opinion for English and Urdu when its output folder is
  placed in the project. It never replaces the baseline model and
  its score is not evidence.
- **Live evidence search.** Each check searches official Pakistani
  government and institution websites first (including `*.gov.pk`
  sources), then fact-checkers, then trusted Pakistani and
  international outlets such as Dawn, Geo News, ARY News, Express
  Tribune, Business Recorder, BBC, Reuters, and AP. Search uses
  Google News RSS with Bing News RSS as fallback — no API key.
  Copied or syndicated reports are deduplicated and counted once,
  and one independent source alone is only "partly supported".
- **Claim-by-claim verification.** English and Urdu text is split
  into individual factual claims. Each claim is searched separately
  and given its own status: SUPPORTED, CONTRADICTED,
  PARTLY SUPPORTED, MISLEADING, OUT OF CONTEXT, MIXED EVIDENCE,
  UNVERIFIED, or VERIFICATION UNAVAILABLE — with supporting and
  contradicting source links, publisher, and date.
- **12 CrewAI agents (optional Deep Check).** One click —
  **Run ML + CrewAI together** — runs the ML model, transformer
  status, live evidence, claims, and 12 specialist agents in one
  panel and returns one final answer:
  Verdict → Why → Claim check → Sources → Background information →
  Model scores → What is still unknown. Per-agent notes stay
  internal; the reader sees one answer, once.
- **Knowledge Sources Agent.** Collects background information from
  Wikipedia, IMF, Pakpedia, Urdu Wikipedia, HEC National Digital
  Library, UrduPoint, and ELIB.PK. Reference and library sources give
  context only — background alone can never flip a verdict to real.
- **Where data was collected.** Every Deep Check shows a transparency
  table while it runs and again in the final result:

  ```text
  Agent → Website → Domain → Status → Items → Links
  ```

  Status is honest: Collected, Searched — nothing relevant,
  Unavailable, or Skipped with the reason. Only sources actually
  searched in that run are listed, with real links. Local rows
  (dataset, ML model, transformer) are labelled local.
- **Gemini first, Groq fallback.** Deep Check runs on Gemini first.
  If Gemini does not respond, times out, hits quota, or returns an
  empty answer, Groq automatically reruns the crew. The final answer
  names the provider that completed it. Either provider can run
  alone, and the normal Fast Check needs neither.
- **Link checking.** Paste a YouTube link (title, description, and
  original-language captions when available), an X post link, or a
  news-article link. The result shows what was extracted, the word
  count, publisher and date when available, and any limitation.
  Private or blocked content fails with a clear message and a
  manual-text fallback; protections are never bypassed.
- **Saved history and feedback (optional).** With MongoDB configured,
  checks are saved to the `signallens_db` database (metadata,
  prediction, and evidence provenance — full text is not stored by
  default), with a saved-history view and Real/Fake/Uncertain
  feedback buttons. Without MongoDB the app runs exactly the same.
- **Safety built in.** Invented URLs are stripped from agent answers,
  certainty claims are scrubbed, unsupported verdicts are downgraded,
  per-IP rate limits and strict security headers are applied, private
  or local-network links are blocked, and secrets live only in `.env`.

## The 12 CrewAI agents

| # | Agent | Job |
|---|---|---|
| 1 | News Extraction | Reads the submitted news and its source details |
| 2 | Dataset and Model | Picks the correct language dataset/model record and reports model scores exactly as given |
| 3 | Claim Extraction | Splits the news into checkable factual claims |
| 4 | Official Source | Checks official government and institution sources first |
| 5 | External Website Research | Checks trusted news websites |
| 6 | Fact-Checking | Checks fact-checkers and their verdict wording |
| 7 | Date and Old News | Catches old news shared as breaking news |
| 8 | Contradiction and Mixed Evidence | Weighs supporting against contradicting reports |
| 9 | Knowledge Sources | Collects background from Wikipedia, IMF, Pakpedia, Urdu Wikipedia, HEC National Digital Library, UrduPoint, and ELIB.PK |
| 10 | Source Independence | Makes sure copied reports count once, not as many sources |
| 11 | Devil's Advocate Cross-Check | Argues against the leading verdict to test it |
| 12 | Final Editor | Writes the one final answer |

Agents have no browsing tool. All searching and collection happens
before the agents run, and agents may cite only the retrieved links.

## How it works

```text
News text or link
        │
        ▼
Language detection (English / Urdu / Punjabi)
        │
        ├──► TF-IDF + Logistic Regression ──► Real % / Fake % (writing style)
        ├──► Transformer second opinion ────► optional local pattern score
        ├──► Live evidence search ──────────► official → fact-check → trusted news
        ├──► Claim-by-claim verification ───► one status per claim
        └──► Knowledge collection ──────────► Wikipedia / IMF / Pakpedia / …
        │
        ▼
Where data was collected  (Agent → Website → Domain → Status → Items → Links)
        │
        ▼
12 CrewAI agents check together (Gemini first, Groq fallback)
        │
        ▼
One final answer, verdict first: REAL NEWS / FAKE NEWS / UNCERTAIN — VERIFY
```

The same `clean_text()` function is used in training and in the live
app, so the TF-IDF vocabulary always matches prediction-time words.

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript (no build step, no external CDNs) |
| Backend | Python + Flask |
| ML | TF-IDF + Logistic Regression, scikit-learn, NLTK, Pandas, NumPy |
| Transformer (optional) | `microsoft/mdeberta-v3-base`, local inference only |
| Agents (optional) | CrewAI, Gemini first with Groq fallback |
| Evidence | Google News RSS, Bing News RSS fallback, MediaWiki API |
| Database (optional) | MongoDB Atlas + PyMongo, database `signallens_db` |
| Link checking | yt-dlp (YouTube), X oEmbed, article HTML extraction |
| Tests | pytest — **200 tests passed** |

## Datasets and honest metrics

Scores below are held-out test results — data the model never saw in
training. They are not a promise about every future story.

**English** — 15,895 training items: public Fake/Real News dataset
(6,306 after cleaning), 640 recent real articles from Dawn, Geo News,
ARY News, Express Tribune, Business Recorder, Daily Times, and BBC,
1,065 verified-false claim texts from Soch Fact Check, and a capped
balanced sample of 7,884 items from the Hugging Face
`GonzaloA/fake_news` dataset.

| English holdout | Score |
|---|---:|
| Current real articles correct | **96.2%** |
| Verified-false claims correct | **98.1%** |
| Balanced score | **97.2%** |
| Legacy test split | 91.6% |

The fake side of the current holdout is short verified-false claims,
not full-length fake articles, so that score is easier than judging a
full fake story written like today's news.

**Urdu** — Ax-to-Grind Urdu dataset, 8,597 items used
(4,482 Real, 4,115 Fake). Held-out accuracy: **86.3%**.

**Punjabi** — FactDrill `vishwas_punjabi` claims plus BBC Punjabi
articles, 1,133 items. The set is small and source-mismatched, so
Punjabi checking is labelled experimental. Punjabi means Gurmukhi
script; Shahmukhi Punjabi and Saraiki are not covered.

**Transformer** — `microsoft/mdeberta-v3-base`
(278,810,882 parameters) fine-tuned on 14,740 balanced English/Urdu
items and tested on 3,843 held-out items:

| Transformer public held-out test | Score |
|---|---:|
| Overall | **95.16%** |
| English | **97.90%** |
| Urdu | **92.19%** |

These are public held-out results, not current Pakistani-news
results. The transformer ships as an optional second opinion only.

Logistic Regression was selected over Multinomial Naive Bayes and
Random Forest on the legacy held-out split (93.58% vs 90.57% vs
90.02%) because a linear model generalises better on sparse TF-IDF
features and stays directly explainable through its coefficients —
which is how the word signals in the UI are produced.

## Run it locally

### Windows (recommended)

```powershell
cd F:\Adeeb_lab_Technology\fake-news-detector
git pull
.\run_local.ps1
```

`run_local.ps1` uses Python 3.12 in `.venv-crew` (CrewAI needs
Python 3.10–3.13), creates `.env` from `.env.example` only when
`.env` is missing, never overwrites `.env`, `.venv-crew`, or the
transformer folder, installs packages only when imports are missing,
picks a free local port, and prints the page and `/api/health` URLs.
If PowerShell blocks scripts, run
`powershell -ExecutionPolicy Bypass -File .\run_local.ps1` once.

### Manual setup (any OS)

```bash
cd fake-news-detector
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:5000>. The trained models are included,
so Fast Check works immediately — no dataset download, no API key.

For the optional CrewAI Deep Check, use Python 3.12 or 3.13:

```bash
pip install -r requirements-crewai.txt
```

## Environment setup

Copy `.env.example` to `.env` in the project folder and fill in only
what you use. Fast Check needs none of these.

```text
GEMINI_API_KEY=your-gemini-key
GROQ_API_KEY=your-groq-key
MONGODB_URI=your-mongodb-connection-string
MONGODB_DATABASE=signallens_db
```

Optional settings (models, timeouts, rate limits, history privacy,
transformer folder) are documented in `.env.example`. Keys and
connection strings are secrets: keep them only in `.env`, never in
code, chat, or GitHub. Placeholder values count as not set.

## API endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Web interface |
| `/api/predict` | POST | Check `{"headline", "text"}` — verdict, probabilities, evidence, claims |
| `/api/predict-url` | POST | Extract and check `{"url"}` (YouTube / X / news article) |
| `/api/verify-claims` | POST | Claim-by-claim verification only |
| `/api/deep-check` | POST | ML + CrewAI together; send `"async": true` for a background job |
| `/api/deep-check/<job_id>` | GET | Poll a Deep Check job, including the collection log |
| `/api/health` | GET | Service, model, provider, and storage status |
| `/api/model` | GET | Model card: dataset, metrics, comparison |
| `/api/model-performance` | GET | Held-out metrics per language |
| `/api/languages` | GET | Supported languages |
| `/api/history` | GET | Saved checks (MongoDB; private by default in production) |
| `/api/analysis/<id>` | GET | One saved analysis |
| `/api/analysis/<id>/feedback` | POST | Save a Real/Fake/Uncertain correction |

## Project structure

```text
fake-news-detector/
├── app.py                     # Flask app and API routes
├── run_local.ps1              # One-command Windows local run
├── render.yaml                # Render deployment (frontend + backend)
├── Procfile                   # Same start command for other hosts
├── requirements.txt           # Runtime dependencies
├── requirements-crewai.txt    # Optional CrewAI Deep Check
├── src/
│   ├── preprocessing.py       # Cleaning, stemming, text statistics
│   ├── predictor.py           # Model loading, prediction, word signals
│   ├── overall.py             # Evidence-first verdict headline
│   ├── evidence.py            # Live official/fact-check/trusted search
│   ├── claims.py              # Claim-by-claim verification
│   ├── knowledge_sources.py   # Wikipedia/IMF/Pakpedia/HEC/… collection
│   ├── collection_log.py      # Where data was collected table data
│   ├── combined.py            # One-click ML + CrewAI panel
│   ├── deep_check.py          # 12 CrewAI agents, Gemini/Groq providers
│   ├── deep_jobs.py           # Background Deep Check jobs
│   ├── link_extractor.py      # YouTube / X / article extraction
│   ├── transformer_inference.py  # Optional local transformer score
│   ├── database.py            # Optional MongoDB layer
│   ├── train.py               # English training and evaluation
│   └── train_multilingual.py  # Urdu and Punjabi training
├── templates/index.html       # Web interface
├── static/                    # CSS and JavaScript
├── models/                    # Trained models, vectorizers, metrics
├── tests/                     # pytest suite (200 tests)
├── screenshots/               # UI screenshots
└── *_GUIDE.md                 # Dataset, evidence, CrewAI, MongoDB guides
```

## Tests

```bash
python -m pytest -q
```

**200 passed.** The suite covers preprocessing, predictions,
evidence states with mocked search, claim statuses, the collection
log, combined ML + CrewAI flow, agent answer guards, knowledge
sources, link extraction and SSRF blocking, MongoDB behaviour with a
fake in-memory database, rate limits, security headers, and the
verdict-first UI.

## Deployment

SignalLens deploys as **one Render web service**. The Flask app in
`app.py` serves the frontend pages (`templates/` and `static/`) and
the backend API (`/api/*`) together from the same service, so the
frontend and backend are not deployed separately. Splitting the
frontend to a static host such as Vercel does not fit this project:
the pages are rendered by Flask, the trained model files in
`models/` must sit next to the API, and Deep Check runs long
background jobs that the browser polls on the same server.

`render.yaml` in this repository already contains the full setup:
Python 3.12.3, the build command, the start command, the health
check path, and every environment variable name. No real secret
value is stored in the repository.

### Deploy on Render (Blueprint)

1. Push this repository to GitHub (keep the `LICENSE` file that is
   already in the GitHub repository).
2. In Render, choose **New → Blueprint** and select this repository.
   Render reads `render.yaml` and shows one web service named
   `signallens-fake-news-detector`.
3. Render asks for the secret values listed below. Type them in the
   Render dashboard only. Never put a real key in GitHub, in
   `render.yaml`, in a screenshot, or in chat.
4. Choose **Apply**. The build installs `requirements.txt` plus
   `requirements-crewai.txt`, so both Fast Check and the 12-agent
   Deep Check are available live. The first build takes several
   minutes because CrewAI is a large package.
5. When the service shows **Live**, open its URL. The home page is
   the frontend, and `https://<your-service>.onrender.com/api/health`
   is the health check. It should return `"status": "ok"` with
   `"model_loaded": true`. The health response also shows whether
   CrewAI is installed and whether the Gemini and Groq keys are set
   (it never shows the keys themselves).
6. Test one real check on the live page: paste a full English news
   article and run Fast Check, then run one Deep Check and wait for
   the one final answer.

### Environment variables

Fast Check needs no variable at all. Every variable below is
optional, and the app says honestly on screen when a part is not
configured.

| Variable | Required? | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | For Deep Check | First Deep Check provider. Typed in Render only. |
| `GROQ_API_KEY` | For Deep Check | Fallback provider if Gemini does not respond. Either key can run alone. |
| `MONGODB_URI` | Optional | MongoDB Atlas connection string for saved history. Without it, checks still run and nothing is saved. |
| `MONGODB_DATABASE` | Optional | Database name. `render.yaml` sets `signallens_db`. |
| `SIGNALLENS_ADMIN_TOKEN` | Optional | Long private token to read saved history in production with the `X-SignalLens-Admin-Token` header. History stays private without it. |
| `PYTHON_VERSION` | Set for you | `3.12.3` in `render.yaml`. CrewAI needs Python 3.10–3.13. |
| `SIGNALLENS_ENV` | Set for you | `production` in `render.yaml`. |
| `SIGNALLENS_TRUST_PROXY` | Set for you | `1` in `render.yaml`, because Render terminates HTTPS in front of the app. |

More optional settings (provider model names, timeouts, rate
limits, evidence and claim switches) are documented with
placeholders in `.env.example`. The same names work in the Render
dashboard.

### Free plan: what to expect

- The free service sleeps after inactivity. The first request after
  sleep can take about 50 seconds while it wakes up. This is
  normal on the free plan, not an error.
- The free plan has 512 MB of memory. Fast Check is light, but
  CrewAI Deep Check is heavy: a live Deep Check run may be slow or
  may run out of memory on the free plan. If that happens, Fast
  Check keeps working, and Deep Check needs a larger Render plan.
  This limit is stated here instead of being hidden.
- The start command uses one worker with threads on purpose. Deep
  Check jobs and rate limits live in that one server process; with
  two workers a polling request could reach the wrong worker and
  get a 404 for a job that is still running.
- Saved history needs MongoDB Atlas. In Atlas, allow network access
  for the Render service and use a database user with read/write
  access to `signallens_db`. The connection string goes only into
  the Render dashboard.

## Limitations

- The ML model reads writing style, not truth. A well-written false
  story can score as real, and real news in an unusual style can
  score as fake. That is why evidence is shown separately.
- Evidence search depends on what sources have published and search
  indexes have picked up. Very new or local news may return
  Unverified until reports appear. Unverified never means fake.
- One source is not proof. SignalLens needs at least two independent
  sources before it calls a claim supported.
- Short text, headlines alone, social posts, and speech transcripts
  are weaker than full articles and are labelled as such.
- Punjabi checking is experimental (small dataset). Roman Urdu,
  Shahmukhi Punjabi, and Saraiki are not covered.
- Deep Check needs a Gemini and/or Groq key and uses provider quota:
  12 agent turns per run. Fast Check is free and needs no key.
- The transformer folder is local only and is not stored in this
  repository.
- On Render's free plan the service sleeps when idle (first
  request about 50 seconds) and Deep Check may run out of the
  512 MB memory. See "Deployment" above.

## License

See the `LICENSE` file in this repository.

---

Prepared by **Muhammad Akhtar** — Python · Flask · scikit-learn ·
NLTK · TF-IDF · CrewAI · MongoDB
