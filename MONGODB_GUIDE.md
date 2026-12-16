# SignalLens MongoDB Guide (simple steps)

MongoDB is **optional**. SignalLens Fast Check and Deep Check work
without it. With MongoDB, SignalLens saves each check's metadata,
prediction, evidence links, Deep Check report, and your feedback, so
you get a **Saved checks** history on the page.

**Privacy rule:** your full submitted text is **not** saved by
default. SignalLens stores a short headline/title, a hash (fingerprint)
of the input, the verdict, and evidence source links. Saved analyses
auto-delete after 90 days (TTL). Full text is stored only if you
deliberately set `SIGNALLENS_STORE_FULL_TEXT=1`.

**Never paste your MongoDB connection string or password in chat,
GitHub, screenshots, or the ZIP.** It is a secret, like a password.

## Option A — MongoDB Atlas free tier (recommended)

1. Go to <https://www.mongodb.com/atlas> and create a free account.
2. Create a **free M0 cluster** (512 MB is plenty for SignalLens).
3. **Database Access** → Add a database user with a strong password.
   Save the password privately (password manager / notebook), not in
   the project folder.
4. **Network Access** → Add your current IP address.
   - Do **not** use `0.0.0.0/0` (allow from anywhere) except for a
     short test, and remove it after. Anyone with your password could
     then try to connect from anywhere.
   - If your home IP changes and saving stops, add the new IP here.
5. **Connect** → **Drivers** → copy the connection string. It looks
   like `mongodb+srv://<username>:<password>@<cluster>.mongodb.net/...`
   Replace `<password>` with your real password **only in your
   private `.env` file or PowerShell** (next step), never in a
   file you share.

## Run SignalLens with MongoDB (Windows)

**Option A — `.env` file (recommended, set once).**
Copy `.env.example` to a new file named exactly `.env` beside
`app.py` (`F:\Adeeb_lab_Technology\fake-news-detector\.env` --
not `.env.txt`), then put your real connection string there:

```text
MONGODB_URI=mongodb+srv://<username>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
MONGODB_DATABASE=signallens_db
```

Replace `<username>`, `<password>` and `<cluster>` with your real
Atlas values in that private file only. `.env` is git-ignored;
never share, screenshot, commit or ZIP it. SignalLens loads it
automatically at startup -- restart after editing:

```powershell
cd F:\Adeeb_lab_Technology\fake-news-detector
.venv-crew\Scripts\Activate.ps1
$env:PORT = "5019"
python app.py
```

**Option B — PowerShell only (gone when the window closes).**

```powershell
cd F:\Adeeb_lab_Technology\fake-news-detector
.venv-crew\Scripts\Activate.ps1
pip install -r requirements.txt
$env:MONGODB_URI = "paste-your-connection-string-here"
$env:MONGODB_DATABASE = "signallens_db"
$env:PORT = "5019"
python app.py
```

If both are set, the PowerShell value wins for that run.

Open <http://127.0.0.1:5019/> and press **Ctrl+F5**.

Check it worked:

1. The privacy note under **Check News** says
   *"Saved checks are on…"*.
2. Run the **Real example**. After the result, a
   **"Was this result right?"** box appears.
3. A **Saved checks** list appears below the checker.
4. Optional API check: open <http://127.0.0.1:5019/api/health> —
   `"storage"` should show `"configured": true, "connected": true`.
   It never shows your connection string.

If the note says *"MongoDB is configured but not reachable"*, check:
password correct, your IP added in Network Access, internet on,
`.env` beside `app.py` with the exact name `.env` (not `.env.txt`),
and SignalLens restarted after editing. Placeholder values copied
from `.env.example` count as not configured.
Fast Check still works either way — saving just pauses.

## Option B — Local MongoDB (no account)

Install **MongoDB Community Edition** from
<https://www.mongodb.com/try/download/community>, start the service,
then:

```powershell
$env:MONGODB_URI = "mongodb://127.0.0.1:27017"
$env:MONGODB_DATABASE = "signallens_db"
```

## What is stored (database `signallens_db`)

| Collection | Contents |
|---|---|
| `analyses` | Input type, headline/title, language, hash, word count, dates (TTL) |
| `claims` | Main claim text + key terms |
| `evidence` | Source name, URL, date, relevance, supporting/contradicting |
| `predictions` | Model name, verdict, confidence, probabilities |
| `verification_results` | Evidence / Deep Check overall status + explanation |
| `deep_checks` | Agent report summary, citations, model, times |
| `agent_logs` | One short summary per CrewAI agent (TTL) |
| `feedback` | Your Real/Fake/Uncertain corrections |

There is no `users` collection because SignalLens has no accounts.

Settings (`.env` file beside `app.py`, or environment variables):

- `MONGODB_URI` — connection string (secret).
- `MONGODB_DATABASE` — default `signallens_db`.
- `SIGNALLENS_STORE_FULL_TEXT=1` — opt in to storing full text
  (not recommended; think about privacy first).
- `SIGNALLENS_RETENTION_DAYS=90` — days before saved analyses expire.

## Backup and safety

- Atlas M0 has no automatic backups. For a student project, export
  occasionally with **MongoDB Compass** (free GUI) or `mongodump`
  if you want a copy.
- Rotate the database password in Atlas if you ever paste the
  connection string anywhere public.
- On Render, add `MONGODB_URI` in the dashboard environment
  variables (already declared `sync: false` in `render.yaml`) and
  allow Render's outbound access in Atlas Network Access — read the
  `0.0.0.0/0` warning above first and use a strong password.

## API

- `GET /api/history?page=1&page_size=10` — saved checks, newest first.
- `GET /api/analysis/<id>` — one saved check with prediction,
  evidence, Deep Check, and feedback.
- `POST /api/analysis/<id>/feedback` with
  `{"corrected_status": "REAL"}` (or `FAKE` / `UNCERTAIN`).
- `GET /api/health` — includes honest storage booleans.


## Saved-history privacy

Locally, saved history stays easy to open. In production
(`SIGNALLENS_ENV=production`), saved-history and analysis-detail
reads are private by default. To read them, set a long private
`SIGNALLENS_ADMIN_TOKEN` in `.env` and send it as the
`X-SignalLens-Admin-Token` header, or explicitly set
`SIGNALLENS_PUBLIC_HISTORY=1` only if you understand everyone can
read saved headlines. Placeholder tokens never work. Feedback
submission can still work while reads are private.
