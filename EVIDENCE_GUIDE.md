# SignalLens live evidence check — simple guide

SignalLens now gives **two separate answers** for every story:

1. **Writing-style verdict** (the ML model) — does the writing look like
   real reporting or fake news? English model test score: **97.2%**.
2. **Live evidence check** (new) — SignalLens searches the internet
   live for the same story on trusted outlets and fact-checkers.

Neither answer is proof. **No model or dataset can give 100% on new
news.** Together, the two answers are much stronger than one alone.

## What the evidence check does

- Takes the important names, places and numbers from your story.
- Searches **Google News with Pakistan locale** (Bing News with
  Pakistan locale if Google does not answer). Pakistani claims add
  a Pakistan query term; Urdu checks use Urdu/Pakistan locale.
  No API key, no account, nothing to install.
- Looks **first on official government/institution websites**
  (for example Press Information Department, State Bank of Pakistan,
  Election Commission, Pakistan Meteorological Department, NDMA,
  HEC, and other `.gov.pk` websites) when they are relevant.
- Looks on trusted outlets on different websites: Dawn, Geo News,
  ARY News, Express Tribune, Business Recorder, The News, Daily
  Times, The Nation, Samaa, Pakistan Today, Hum News, Aaj News,
  Dunya News, Daily Dunya, Express News, Daily Jang, Nawa-i-Waqt,
  BOL News, Dawn News, Pakistan Observer, Daily Pakistan, BBC,
  Reuters, Associated Press, Al Jazeera, etc.
- Looks on fact-checkers: Soch Fact Check, AFP Fact Check,
  Geo Fact Check, Reuters Fact Check, AP Fact Check.
- The same report copied on several websites is shown once and
  counted once — five copies are not five confirmations. The
  official version is the one kept.
- Shows linked cards grouped as **Official sources**,
  **Fact-checks found** and **Trusted news outlets**, each with
  publisher, source type, website and date, so you can open and
  read the reports yourself.

## How to read the evidence answer

| Evidence headline | Meaning |
|---|---|
| Supported by official and trusted sources / Supported by trusted outlets | Same story found from 2+ independent sources on different websites (copies counted once). Good sign, still open one and read. |
| Found on an official source | One official report. Good sign, not final proof — one source alone never is. |
| Found on one trusted outlet | One trusted report. Good sign, not proof. |
| Fact-check found — claim appears debunked | A fact-checker says this claim is false/misleading. Open it first. Do not share. |
| Mixed evidence | A debunk exists AND trusted outlets report something similar. Read the fact-check first; the reports may be about a different detail. |
| No matching report found | Unverified. It may be new, local, or worded differently. Not proof of fake — but do not share yet. |
| Evidence search unavailable | Internet search did not answer. The writing-style result still stands. Check a trusted outlet yourself. |
| Evidence not searched for Punjabi | Punjabi text gets the writing-style result only. |

## Pakistani news — honest reading

SignalLens is tuned for Pakistani stories with official `.gov.pk`
and institution sources first, Pakistani fact-checkers, reputable
Pakistani English/Urdu outlets, Pakistan-locale search, and
name/number/date relevance (for example `100,000` and `100000`
count as the same number). Supported evidence leads the Overall
headline even when the writing-style score leans the other way;
a debunk leads with a fact-check warning; no matching report is
UNVERIFIED, never fake. Short/social/transcript inputs stay
Uncertain for the style verdict.

Measured held-out scores are English current-real **96.2%**,
verified-false claims **98.1%**, balanced **97.2%**, and Urdu
held-out **86.3%**. Those are test-set results, not a promise for
every new Pakistani story. Very new, local, or differently worded
news can still be missed until sources publish and search indexes
them.

## Honest limits

- Very new news may not be in the search index yet.
- A similar headline can be about a different detail — always open it.
- YouTube speeches are searched by video title + key spoken words;
  speech claims match less exactly than written articles.
- Only the claim's key words are sent to the search. Your full text
  is not saved.

## Switch it off (optional)

Evidence search is on by default. To turn it off, set before running:

```powershell
$env:SIGNALLENS_EVIDENCE = "0"
python app.py
```

API users can skip it per request with `"evidence": false`.


## Knowledge Sources Agent (background information)

Deep Check also collects background information from **Wikipedia**
(en.wikipedia.org, public MediaWiki API), **IMF** (imf.org),
**Pakpedia** (pakpedia.pk), **Urdu Wikipedia** (ur.wikipedia.org,
MediaWiki API), **HEC National Digital Library**
(digitallibrary.edu.pk / hec.gov.pk), **UrduPoint**
(urdupoint.com) and **ELIB.PK** (elib.pk), using the same
Google/Bing site search as live evidence for the non-Wikipedia
sources. IMF and HEC are official/institution sources and
UrduPoint is a news outlet. Wikipedia, Urdu Wikipedia and Pakpedia
are reference/background and ELIB.PK is a library/catalogue:
they help with definitions, history and economic context, but
they never decide REAL or FAKE for a current claim alone. HEC
National Digital Library and ELIB.PK full texts are not bypassed;
only publicly visible catalogue/metadata links are collected.
Set `SIGNALLENS_KNOWLEDGE=0` to switch this collection off.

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
