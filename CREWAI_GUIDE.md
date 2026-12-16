# CrewAI Deep Check — simple guide

Deep Check is **optional**. Normal SignalLens (Check News + live
evidence search) works with no API key and no CrewAI.

Deep Check adds **nine specialist CrewAI agents with different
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
9. **Final Editor Agent** — writes the single final answer.

Before the agents run, SignalLens collects external reports in
this order: **official government/institution websites first**
(for example Press Information Department, State Bank of
Pakistan, Election Commission, NDMA, HEC and other `.gov.pk`
websites), then **fact-checkers** (Soch, AFP, Geo, Reuters, AP),
then **trusted news outlets on different websites** (Dawn, Geo,
ARY, Express Tribune, BBC, Reuters, AP, Al Jazeera, ...). The same
report copied across websites is deduplicated and counted once,
with the official version kept.

**You see one final answer only** — never nine separate agent
reports, and no repeated sections. The final answer card shows,
once each: the verdict, a simple reason, a short claim-by-claim
table, the sources used grouped as Official sources /
Fact-checkers / Trusted news outlets (publisher, source type,
website, date, link), and one model pattern-score line (TF-IDF +
transformer, with any disagreement stated). While the agents work,
the page says plainly that they are working together; there is no
invented per-agent progress.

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
  -> Nine specialist CrewAI agents work together internally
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

## Step 1 — Get a Gemini key

1. Open Google AI Studio and create an API key.
2. Keep the key private. **Never paste it in chat, GitHub, or a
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

Open `.env` in Notepad/VS Code and make the Gemini line your real
key (one `KEY=value` per line, no quotes needed):

```text
GEMINI_API_KEY=your-real-key-here
```

The file name must be `.env`, **not** `.env.txt` — Windows hides
extensions, so turn on File Explorer → View → File name extensions
to check. `.env` is git-ignored; never share, screenshot, commit or
ZIP it. SignalLens loads it automatically at startup, so restart
SignalLens after editing it:

```powershell
cd F:\Adeeb_lab_Technology\fake-news-detector
.venv-crew\Scripts\Activate.ps1
$env:PORT = "5019"
python app.py
```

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
3. Click **Run Deep Check**. Nine agents work together; this
   usually takes under two minutes. Keep the page open.
4. Read the **one final answer**: verdict, reason, claim table,
   grouped official/fact-check/trusted sources and pattern
   scores. Open the source links yourself before sharing any news.

Health check: open `http://127.0.0.1:5019/api/health` — under
`deep_check` you should see `"available": true`. The key itself is
never shown.

## Limits — read honestly

- **Quota/cost:** every Deep Check is nine LLM agent turns. Free
  Gemini quota can finish; paid use costs money. SignalLens caps
  Deep Check at 3 runs per 10 minutes per visitor and one at a time.
- **Speed:** much slower than the normal check. Use it only for
  important or doubtful news.
- **Accuracy:** agents review retrieved evidence; they do not know
  facts by themselves and can still be wrong. No 100% promise.
- **Languages:** English and Urdu. Punjabi Deep Check is off,
  because SignalLens does not send Punjabi script text to outside
  services. Normal Punjabi checking still works.
- **Privacy:** the headline/text excerpt and retrieved source
  titles/snippets are sent to Gemini for Deep Check only. Do not
  Deep-Check private documents.
- **Model:** default `gemini/gemini-3.5-flash-lite`. Override with
  `$env:SIGNALLENS_GEMINI_MODEL = "gemini/<model-name>"` if Google
  renames models.

## If Deep Check says setup is missing

That is expected when CrewAI or the key is missing. The message
tells you the exact step. The normal result above it still stands.

## Deep Check error messages — what they mean

- **"CrewAI is not installed yet"** — you started SignalLens from
  `(.venv)` (Python 3.14) or an old server is still answering the
  port. Activate `.venv-crew` and use a fresh port.
- **"Deep Check needs a Gemini API key"** — no real key in the
  project `.env` (beside `app.py`, exact name `.env` not
  `.env.txt`) or in this PowerShell window, the placeholder words
  were left in, or SignalLens was not restarted after editing.
- **"Gemini rejected the API key"** — key wrong, deleted or
  restricted. Make a fresh key in Google AI Studio and set it again
  in the same window, then restart.
- **"Gemini quota/rate limit reached"** — free quota finished (six
  agent turns per Deep Check). Wait, then try once.
- **"Gemini model ... is not available"** — model renamed/retired.
  Remove `SIGNALLENS_GEMINI_MODEL` or set a current model name,
  then restart.
- **"could not reach Gemini"** — network/timeout. Check internet.
- **"took too long"** — agents may still be finishing in the
  background; wait a minute so two crews never spend quota at once.

In every case the normal Check News result above still stands.
