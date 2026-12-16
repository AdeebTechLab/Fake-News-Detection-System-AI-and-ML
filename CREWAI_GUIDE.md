# CrewAI Deep Check — simple guide

Deep Check is **optional**. Normal SignalLens (Check News + live
evidence search) works with no API key and no CrewAI.

Deep Check adds **twelve specialist CrewAI agents with different
jobs** that work together on the claims and the source links
SignalLens already collected from external websites:

1. **News Extraction Agent** — headline, language, source type,
   extraction limits.
2. **Dataset and Model Agent** — selects the correct language
   dataset/model record from SignalLens' shipped metrics files and
   reports the TF-IDF score and transformer second opinion exactly
   as given. It never invents dataset results, and pattern scores
   are never treated as proof.
3. **Claim Extraction Agent** — splits the story into individual
   factual claims.
4. **Official Source Agent** — judges claims first against
   retrieved official government/institution websites.
5. **External Website Research Agent** — judges claims against
   trusted news reports from different websites; copied reports
   count once.
6. **Fact-Checking Agent** — reads retrieved fact-checks by their
   own verdict wording.
7. **Date and Old News Agent** — checks publication dates; an old
   event presented as new is OUT OF CONTEXT.
8. **Contradiction and Mixed Evidence Agent** — compares
   supporting vs contradicting evidence claim by claim.
9. **Knowledge Sources Agent** — background information collected
   before the agents run from Wikipedia, IMF, Pakpedia, Urdu
   Wikipedia, HEC National Digital Library, UrduPoint and ELIB.PK.
   IMF/HEC are official and UrduPoint is a news outlet;
   Wikipedia/Urdu Wikipedia/Pakpedia are reference and ELIB.PK is
   a library catalogue, so reference/library items are context
   only and never decide a current claim alone. HEC NDL / ELIB.PK
   items are public catalogue/metadata links only.
10. **Source Independence Agent** — different websites/publishers,
    copied reports count once, one source is never final proof.
11. **Devil's Advocate Cross-Check Agent** — argues against the
    leading verdict from retrieved evidence only; weak proof stays
    UNVERIFIED or PARTLY SUPPORTED. This strengthens correctness
    honestly — no system can promise a perfect or 100% answer.
12. **Final Editor Agent** — writes the single final answer,
    including a **Background information** section.

Before the agents run, SignalLens collects external reports in
this order: **official government/institution websites first**
(for example Press Information Department, State Bank of
Pakistan, Election Commission, NDMA, HEC and other `.gov.pk`
websites), then **fact-checkers** (Soch, AFP, Geo, Reuters, AP),
then **trusted news outlets on different websites** (Dawn, Geo,
ARY, Express Tribune, Pakistan Today, Hum News, Aaj News, Dunya,
Express News, Daily Jang, BOL News, BBC, Reuters, AP, Al Jazeera,
...). The same
report copied across websites is deduplicated and counted once,
with the official version kept.

**You see one final answer only** — never twelve separate agent
reports, and no repeated sections. The final answer card shows,
once each: the verdict, a simple reason, a short claim-by-claim
table, the sources used grouped as Official sources /
Fact-checkers / Trusted news outlets (publisher, source type,
website, date, link), and one model pattern-score line (TF-IDF +
transformer, with any disagreement stated). While the agents work,
the page says plainly that they are working together; there is no
invented per-agent progress.

### Where data was collected

The screen shows a **Where data was collected** transparency table
while Deep Check runs and in the final result. Each row names the
collector/agent, the exact source website and domain, the honest
status (**Collected**, **Searched, nothing relevant**,
**Unavailable**, or **Skipped** with the reason), how many items
were found, and the collected item titles with real links and
dates. It covers the Official Source Agent, External Website
Research Agent, Fact-Checking Agent, Knowledge Sources Agent
(Wikipedia, IMF, Pakpedia, Urdu Wikipedia, HEC National Digital
Library, UrduPoint, ELIB.PK), the Dataset and Model Agent (local
dataset/model files), and the local TF-IDF/transformer models
(labelled local). Only sources actually searched or read in that
run are listed; no searched source, count, or link is invented.
Collection finishes before the agents start, so the background-job
status carries the real `collection_log` and stage while polling.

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

Agents can cite only links SignalLens retrieved. They cannot invent
sources. The agent verdict is separate from the ML writing-style
verdict, and it is never 100% proof. "No matching report found"
means UNVERIFIED, not fake.

## How CrewAI and the models work together

```text
News text / link
  -> TF-IDF model score (primary, writing style)
  -> External source collection: official websites first,
     fact-checkers, trusted news on different websites
     (copied reports deduplicated, counted once)
  -> Claim-by-claim check (strict editor statuses)
  -> Transformer second opinion (ONLY if trained folder placed locally)
  -> Twelve specialist CrewAI agents work together internally
  -> ONE final answer card (verdict, reason, claim table,
     grouped sources, pattern scores)
```

Both model scores are pattern opinions, not evidence. If TF-IDF and
the transformer disagree, the final answer says the models disagree
and keeps every claim status based only on retrieved sources. If no
trained transformer folder is placed on the server, Deep Check still
works with TF-IDF + evidence + claims and honestly shows
"Transformer second opinion not available on this server".

Agents follow strict fact-checking editor rules: only the provided
search evidence counts; writing style is separate from factual
truth (calm text can be false, emotional text can be true);
missing evidence is UNVERIFIED, never fake; one independent source
alone is not final proof (at most PARTLY SUPPORTED, with a plain
note — copied reports on many websites still count as one); and an
old event presented as new is OUT OF CONTEXT. SignalLens checks
the final answer on the server and strips any invented link before
showing it.

## Important Python note

CrewAI supports **Python 3.10–3.13**. It does not install on
Python 3.14 yet. If your PC Python is 3.14, install Python 3.12 or
3.13 from python.org and make a separate environment for Deep Check.
Normal SignalLens still runs on 3.14.

## Step 1 — Get a Gemini key and/or a Groq key

Deep Check provider order is **Gemini first, Groq fallback**. If
Gemini does not respond, times out, hits quota, returns a
network/server error, uses an invalid/unavailable model, or
returns empty/invalid crew output, Groq reruns the ten-agent crew
next. They never run in parallel, and you still see one final
answer naming the provider that completed it. Either key can be
used alone: Gemini missing means Groq runs directly; Groq missing
means Gemini only; both missing means Deep Check shows setup steps
and Fast Check still works.

1. Open Google AI Studio and create a Gemini API key, and/or open
   Groq Console and create a Groq API key.
2. Keep keys private. **Never paste them in chat, GitHub, or a
   screenshot.** If a key is ever shared, delete it and make a new one.

## Step 2 — Install (Python 3.12/3.13 environment)

```powershell
cd F:\Adeeb_lab_Technology\fake-news-detector
py -3.12 -m venv .venv-crew
.venv-crew\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-crewai.txt
```

## Step 3 — Put the key in `.env` (recommended) or PowerShell

**Option A — `.env` file (set once, works every run).**
In the project folder, copy `.env.example` to a new file named
exactly `.env`, beside `app.py`:

```text
F:\Adeeb_lab_Technology\fake-news-detector\.env
```

Open `.env` in Notepad/VS Code and replace the placeholder values
with your real keys (one `KEY=value` per line, no quotes needed).
Leave a provider placeholder unchanged if you do not use it:

```text
GEMINI_API_KEY=your-real-key-here
```

The file name must be `.env`, **not** `.env.txt` — Windows hides
extensions, so turn on File Explorer → View → File name extensions
to check. `.env` is git-ignored; never share, screenshot, commit or
ZIP it. SignalLens loads it automatically at startup, so restart
SignalLens after editing it:

After `git pull`, the one-command local start is:

```powershell
cd F:\Adeeb_lab_Technology\fake-news-detector
.\run_local.ps1
```

It prints a fresh local page URL and health URL, uses
`.venv-crew`, and never overwrites `.env` or the transformer
folder.

**Option B — PowerShell only (gone when the window closes).**

```powershell
$env:GEMINI_API_KEY = "paste-key-here"
$env:PORT = "5019"
python app.py
```

If both are set, the PowerShell value wins for that run.

**Mistakes that make Deep Check say "key missing":**

1. The prompt must show `(.venv-crew)`, not `(.venv)`. CrewAI is
   installed in `.venv-crew` (Python 3.12), not in the normal
   Python 3.14 `.venv`.
2. `.env` is in the wrong folder or named `.env.txt`. It must sit
   beside `app.py` inside `fake-news-detector`, named exactly
   `.env`. Check in PowerShell (shows True/False only, never the
   key): `Test-Path .\.env`
3. You edited `.env` (or set the PowerShell value) **after** the
   server already started. Restart SignalLens, then Deep Check.
4. Replace the placeholder words with the real key. Leaving
   `your_private_key_here` / `paste-key-here` counts as no key.

## Step 4 — Check it

1. Open `http://127.0.0.1:5015/` and press Ctrl+F5.
2. Run a normal check first (**Real example → Check News**; do not
   test Deep Check with a YouTube link first — video transcripts
   can be blocked by YouTube and confuse the test). Model score
   should read **97.2%** and the Live evidence check box should
   appear.
3. Click **Run Deep Check**. Twelve agents work together; this
   usually takes under two minutes. Keep the page open.
4. Read the **one final answer**: verdict, reason, claim table,
   grouped official/fact-check/trusted sources and pattern
   scores. Open the source links yourself before sharing any news.

Health check: open the health URL printed by `run_local.ps1` —
under `deep_check` you should see `"available": true`,
`gemini_key_set`, `groq_key_set`, and provider order
`["gemini", "groq"]`. Keys themselves are never shown.

## Limits — read honestly

- **Quota/cost:** every Deep Check is twelve LLM agent turns. Free
  Gemini/Groq quota can finish; paid use costs money. If Gemini
  partly uses quota and then fails, Groq reruns all twelve agents, so
  fallback can use quota on both providers. SignalLens caps Deep
  Check at 3 runs per 10 minutes per visitor and one at a time.
- **Speed/timeout:** much slower than the normal check. The browser
  starts a background job and polls honest status; overall limit
  is `SIGNALLENS_DEEP_TIMEOUT` (default 300 seconds), with the
  first provider capped by `SIGNALLENS_DEEP_PROVIDER_TIMEOUT`
  (default 150 seconds) so fallback time remains. A timed-out
  provider crew is stopped before the next provider starts.
  Use Deep Check only for important or doubtful news.
- **Accuracy:** agents review retrieved evidence; they do not know
  facts by themselves and can still be wrong. No 100% promise.
- **Languages:** English and Urdu. Punjabi Deep Check is off,
  because SignalLens does not send Punjabi script text to outside
  services. Normal Punjabi checking still works.
- **Privacy:** the headline/text excerpt and retrieved source
  titles/snippets are sent to Gemini, and to Groq only if fallback
  runs, for Deep Check only. Do not Deep-Check private documents.
- **Models:** Gemini default `gemini/gemini-3.5-flash-lite`
  (`SIGNALLENS_GEMINI_MODEL`). Groq default model ID
  `openai/gpt-oss-120b` (`SIGNALLENS_GROQ_MODEL`), reached through
  Groq's OpenAI-compatible endpoint
  `https://api.groq.com/openai/v1`. Override either variable if a
  provider renames or retires a model, then restart.

## If Deep Check says setup is missing

That is expected when CrewAI or the key is missing. The message
tells you the exact step. The normal result above it still stands.

## Deep Check error messages — what they mean

- **"CrewAI is not installed yet"** — you started SignalLens from
  `(.venv)` (Python 3.14) or an old server is still answering the
  port. Activate `.venv-crew` and use a fresh port.
- **"Deep Check needs a Gemini or Groq API key"** — no real key in the
  project `.env` (beside `app.py`, exact name `.env` not
  `.env.txt`) or in this PowerShell window, the placeholder words
  were left in, or SignalLens was not restarted after editing.
- **"Gemini/Groq rejected the API key"** — key wrong, deleted or
  restricted. Make a fresh key in that provider console and set it
  again in `.env`, then restart. If the other provider is set, it
  is tried next automatically.
- **"Gemini/Groq quota/rate limit reached"** — free quota finished
  (twelve agent turns per Deep Check). Wait, then try once.
- **"Gemini/Groq model ... is not available"** — model
  renamed/retired. Remove the matching model variable or set a
  current model name, then restart.
- **"could not reach Gemini/Groq"** — network/timeout. Check internet.
- **Both providers failed** — the message gives both reasons
  plainly. Fix the key/model/quota problem shown, then try once.

In every case the normal Check News result above still stands.


## ML + CrewAI together (one click)

Use **Run ML + CrewAI together** on the text tab, link tab, or result
panel. One panel shows: 1) TF-IDF ML result, 2) transformer second
opinion/status, 3) live evidence and claims, 4) CrewAI 9
agents/provider status (Gemini first, Groq fallback), and 5) one
final answer. If CrewAI or a provider key is missing/fails, the ML,
transformer status and evidence still show with the exact CrewAI
blocker and a deterministic evidence-first final answer. Model scores
are pattern opinions, not evidence; missing evidence is UNVERIFIED.
Punjabi ML still runs, but CrewAI is refused for Punjabi so script
text is not sent outside.
