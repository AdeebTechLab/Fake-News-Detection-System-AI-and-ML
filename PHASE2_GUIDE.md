# SignalLens Phase 2 — Fast Check stabilisation

Phase 2 makes the normal (no-Gemini) check safer to run and its
confidence numbers honest. It does not change the ML models, the
verdicts, or the evidence search.

## What changed

### 1. Rate limits on Fast Check

Per-IP sliding-window limits, generous for a person or a classroom
demo, a brake on scripted hammering:

| Endpoint | Default limit |
|---|---|
| `POST /api/predict` | 60 checks / 10 minutes |
| `POST /api/predict-url` | 30 checks / 10 minutes |
| `POST /api/deep-check` | 3 / 10 minutes (unchanged) |
| history / feedback | 60 / 10 per 10 minutes (unchanged) |

Over the limit you get HTTP 429 JSON — `code: "rate_limited"`,
`retry_after_seconds`, a `Retry-After` header, and
`X-RateLimit-Limit/Remaining/Reset` headers on limited endpoints.

Tune without code changes (PowerShell, before starting the server):

```powershell
$env:SIGNALLENS_PREDICT_LIMIT = "120"
$env:SIGNALLENS_PREDICT_URL_LIMIT = "60"
$env:SIGNALLENS_RATE_WINDOW_SECONDS = "600"
```

Honest limit: the limiter is per-process memory. Two Gunicorn
workers on Render means at most twice the configured limit, and a
restart clears the counters. It is an abuse brake, not a quota
system. Behind Render's proxy, `render.yaml` sets
`SIGNALLENS_TRUST_PROXY=1` so each visitor gets their own bucket;
never set that on a directly-exposed server, or clients could spoof
`X-Forwarded-For` and dodge the limit.

### 2. Security headers

Every response now carries a strict Content-Security-Policy
(`default-src 'none'; script-src 'self'; style-src 'self'; …` — the
page loads only its own CSS/JS and talks only to its own API;
examples travel in a JSON data block, not executable inline script),
plus `X-Content-Type-Options`, `X-Frame-Options`,
`Referrer-Policy`, `Permissions-Policy`,
`Cross-Origin-Opener-Policy`, `Cache-Control: no-store` on API
responses, and an `X-Request-ID`. `Strict-Transport-Security` (HSTS)
is sent only over HTTPS (force with `SIGNALLENS_HSTS=1`), never on a
plain-http localhost run.

### 3. Structured logging, no private content

One JSON log line per request on the `signallens` logger: timestamp,
request id, method, path (no query string), status, duration, and
the client IP as a short hash. Headlines, article text, URLs and
keys are never logged. Set the level with the usual Python logging
configuration; the app itself stays quiet unless logging is enabled.

### 4. Stricter input handling

`headline`/`text`/`url` must be text (numbers/objects are rejected
with 400 `invalid_input`, not silently coerced), `evidence` must be
true/false, URLs are capped at 2,048 characters, and NUL/control
characters are refused. Existing caps stay: 1 MB request body,
500-character headline, 30,000-character article.

### 5. Confidence calibration — measured, honestly

`python -m src.evaluate_calibration` retrains the *candidate* models
with the training recipe and measures calibration only on unseen
holdouts (the shipped models are refit on all data, so scoring them
on their own holdouts would flatter them). It needs the raw training
cache under `data/raw/`; without it, sections report `unavailable`
instead of inventing numbers. Results: `reports/calibration.json`,
summarised in `GET /api/model-performance`.

Measured 2026-12-15 on this machine:

| Holdout | n | Accuracy | Brier ↓ | ECE ↓ | Mean confidence |
|---|---:|---:|---:|---:|---:|
| English current-news (157 real + 266 fake claims) | 423 | 97.4% | 0.0365 | 0.0893 | 88.5% |
| English legacy test | 1,262 | 91.6% | 0.0664 | 0.0625 | 85.9% |
| Urdu held-out | 1,720 | 86.3% | 0.1026 | 0.0711 | 79.7% |
| Punjabi held-out (experimental, source-mismatched) | 227 | 100% | 0.0039 | 0.0478 | 95.2% |

Reading it plainly: Brier 0.25 is what always guessing 50% scores, so
all models beat that clearly. ECE around 0.06–0.09 means the stated
probability is typically within about 6–9 points of the observed
rate. The models are **under-confident** overall (mean confidence
below accuracy): a "90%" result has usually been right more often
than 90% on these holdouts — but the fake side of the English
current holdout is short claims, not full fake articles, and the
Punjabi numbers come from a small source-mismatched set, so do not
quote them as real-world guarantees. Calibration is measured in
this phase, not applied: shipped probabilities are unchanged.
Recalibration (e.g. temperature scaling) is a later phase and must
be validated on data the recalibrator never saw.

### 6. Frozen future-news test set

`data/future_news_test.json` is the scaffold for testing on news
published **after 2026-12-15**: real cases only, each with a real
source URL, publisher, publication/collection dates, and an
expected verdict taken from the publisher or a fact-checker. Cases
are never trained on; a case marked `used_for_training` fails
validation. It ships empty on purpose — accuracy stays `null` until
real cases are added, because invented cases would prove nothing.

```powershell
python -m src.future_news   # validates + writes reports/future_news_record.*
```

## Run it (fresh port 5016)

```powershell
cd F:\Adeeb_lab_Technology\fake-news-detector
.venv-crew\Scripts\Activate.ps1
pip install -r requirements.txt
$env:GEMINI_API_KEY = "paste-your-real-key-here"
$env:PORT = "5016"
python app.py
```

Open `http://127.0.0.1:5016/`, press **Ctrl+F5**, then
**Real example → Check News**. The example buttons, result, evidence
box and Deep Check panel should all work under the strict CSP; if a
browser console shows a CSP violation, that is a bug to report, not
something to silence by weakening the policy.
