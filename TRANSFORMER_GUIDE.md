# SignalLens transformer experiment guide

## Easy meaning

- **Dataset rows** = news examples used for learning.
- **Model parameters** = the size of the model brain.
- One million rows does not mean one million parameters.
- A model with hundreds of millions of parameters can understand meaning better, but it can still be wrong. It never gives honest 100% accuracy.

SignalLens still uses the fast shipped model: **TF-IDF + Logistic Regression**.
The transformer below is an experiment only. It will replace the shipped model only if it clearly beats it on the same frozen unseen English and Urdu tests.

## Recommended model

First experiment: **`microsoft/mdeberta-v3-base`**

- About **276 million parameters**
- English and Urdu script
- MIT licence
- Model card: https://huggingface.co/microsoft/mdeberta-v3-base

Lighter fallback: **`distilbert/distilbert-base-multilingual-cased`** (about 134 million parameters, Apache-2.0).

Safe substitute if mDeBERTa training is unstable: **`FacebookAI/xlm-roberta-base`** (about 279 million parameters, MIT).

Render Free has very little CPU/RAM, so a base transformer is not a realistic normal Render Free service. Train in Colab first. Deployment needs a measured INT8 ONNX test or a larger instance/external inference service.

## Google Colab steps for Muhammad Akhtar

1. Open `SignalLens_Transformer_Colab.ipynb` in Google Colab.
2. Click **Runtime → Change runtime type → GPU → Save**.
3. Click **Runtime → Run all**.
4. Wait until the last cell says `DONE`.
5. Download `signallens-transformer-output.zip`. A copy is also saved to Google Drive if Drive permission is approved.
6. Send back `metrics.json` or a screenshot of the final metrics.
7. Do not send any API key. This notebook needs no Gemini or MongoDB secret.

Training is **not done** until Muhammad Akhtar runs the notebook and sends the metrics/output.

### Troubleshooting: protobuf / sentencepiece VersionError

If Cell 5 (`AutoTokenizer.from_pretrained('microsoft/mdeberta-v3-base')`)
fails with `VersionError: ... gencode 7.36.1 runtime 6.33.6` while loading
`sentencepiece_model.proto`, the cause is sentencepiece 0.2.3: its
generated protobuf code needs protobuf runtime 7.36.1 or newer, but Colab
ships protobuf 6.33.6. Do not upgrade protobuf alone (other Colab packages
expect the 6.33 line). The notebook install cell now pins the compatible set:

```text
transformers==4.57.6
sentencepiece==0.2.2
protobuf==6.33.6
```

Fix steps: use the updated notebook, click **Runtime → Restart session**
(this clears the already-imported broken sentencepiece module), confirm the
T4 GPU runtime is still selected, then **Runtime → Run all**. Cell 1 prints
`protobuf: 6.33.6 | sentencepiece: 0.2.2` and imports
`sentencepiece_model_pb2` as an early check before dataset download/training.

### Troubleshooting: padding ValueError in Trainer.train

If Cell 5 fails in `trainer.train()` with
`ValueError: expected sequence of length 86 at dim 1 (got 69)`, the cause
is variable-length tokenized articles being stacked without padding.
The notebook now uses `DataCollatorWithPadding(tokenizer=tokenizer)`
(passed as `data_collator=` to `Trainer`), drops the raw `text` column
after tokenization (`remove_columns=['text']`), and prints a padded
batch shape smoke check before training. Use the updated notebook,
confirm T4 GPU, then **Runtime → Run all** again. No restart is needed
for this fix unless Colab asks for one.

## What the notebook does

- Checks GPU.
- Downloads English `GonzaloA/fake_news` and Urdu Ax-to-Grind data.
- Removes the Reuters shortcut word from English text.
- Cleans, de-duplicates and checks train/test leakage.
- Balances English training size against Urdu so English does not dominate.
- Fine-tunes one multilingual transformer for English + Urdu.
- Reports overall, English-only and Urdu-only accuracy, balanced accuracy, macro F1, wrong-confident rate, Brier score and confusion matrix.
- Saves model, tokenizer, `metrics.json` and predictions in a ZIP.

Important: the notebook public test is not the same as SignalLens frozen current Pakistani-news holdout. A good Colab score alone does not prove improvement. The next step after Colab is testing the trained transformer and the shipped baseline on the same frozen unseen English current-news and Urdu holdouts.

## Local experiment scaffold

Check environment only:

```powershell
cd F:\Adeeb_lab_Technology\fake-news-detector
.venv\Scripts\Activate.ps1
python -m src.transformer_experiment --check-env
```

Optional dependencies are in `requirements-transformer.txt`. Do not install them into the normal SignalLens or Render environment. Use Colab or a separate environment.

## Ship rule

Keep TF-IDF + Logistic Regression unless the transformer, on the same frozen holdouts:

- improves macro F1 by at least 1 percentage point;
- improves balanced accuracy by at least 1 percentage point;
- does not increase wrong-confident answers at 65% confidence;
- is reported separately for English and Urdu;
- fits the deployment memory/latency budget with measured results.

## Dataset choices and rejected large options

Recommended first Colab run uses smaller, traceable data rather than a million-row dump:

- English: `GonzaloA/fake_news` — ISOT-derived, old US news, licence not stated on the card; research use only, raw data not redistributed. Reuters shortcut word is stripped in the notebook.
- Urdu: Ax-to-Grind Urdu — public GitHub research dataset already used by SignalLens; 8,597 items were used after cleaning in the shipped Urdu model.

Large options checked and not chosen for the first run:

- `Fruxx/fake-news-dataset` / Arko007 aggregate: about 9.25 million English rows and a 4.42 GB CSV, but per-record provenance is not included in the primary CSV and licence/provenance must be checked with the maintainer. Big rows do not fix label quality or source shortcuts.
- `andyP/fake_news_en_opensources`: millions of English articles, but labels are publisher/type classes such as political, bias, conspiracy and fake; that is not clean article-level REAL/FAKE truth.
- `ioverho/misinfo-general`: 4.16 million English articles from NELA 2017-2022, gated access, CC BY-NC-SA 4.0, publisher-level distant labels rather than article-level fact labels. Useful for out-of-distribution research, not a direct SignalLens replacement dataset.
- `zycaodata/MGFake`: 208,648 synthetic AI-written true/fake articles, CC BY 4.0. Synthetic style is not the same as real Pakistani news.
- `jsl5710/BLUFF`: 202K+ multilingual samples including synthetic/translated content, CC BY-NC-SA 4.0 and held-out test restrictions.
- Hook and Bait Urdu: 78,409 Urdu items, but many short headlines and some translated fake items; SignalLens already tested it and the frozen Urdu holdout got worse, so it is not added again without a new controlled test.
- WELFake/DIFrauD: WELFake has 72,134 English articles; DIFrauD fake-news subset has 20,456 cleaned samples and MIT licence for the benchmark package. Source/Reuters shortcuts and old US-politics domain remain risks, and WELFake label documentation has known confusion in some copies, so labels must be audited before use.

Correct-response limit: a transformer still judges text patterns. Current news correctness also needs live evidence, claim-by-claim checking, dates, publisher context and UNVERIFIED when proof is missing.

## After Colab: transformer second opinion in Deep Check

Training in Colab does not change SignalLens by itself. To let CrewAI
and the transformer work together locally:

1. Download `signallens-transformer-output.zip` from Colab.
2. Extract it into the project root `F:\Adeeb_lab_Technology\fake-news-detector`
   so this folder exists: `signallens-transformer-output\`
   (it contains `config.json`, model weights, tokenizer files and
   `metrics.json`). Or place the same files in `models\transformer\`.
   Never commit or ZIP these weights; `.gitignore` already excludes them.
3. In the same Python 3.12 `.venv-crew` environment used for CrewAI,
   install the optional inference packages (heavy; local only):

```powershell
cd F:\Adeeb_lab_Technology\fake-news-detector
.venv-crew\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-transformer-inference.txt
```

4. Put `GEMINI_API_KEY` in the project `.env` file (beside
   `app.py`, exact name `.env`) or set it in that PowerShell
   window, then run SignalLens
   on a fresh port. Open `/api/health`: `transformer.available`
   should be `true`. If it is `false`, read `transformer.state` —
   it says honestly whether the folder or the packages are missing.
5. Run a normal check, then **Run Deep Check**. The report shows both
   scores together: TF-IDF (primary) and transformer second opinion.

Rules that do not change: the transformer score is a text-pattern
opinion, never evidence and never 100% proof; agents still cite only
retrieved links; missing evidence stays UNVERIFIED; Punjabi Deep
Check stays off; English and Urdu only for the transformer. SignalLens
loads weights from the local folder only (`local_files_only`) and
downloads nothing at inference time. The TF-IDF model stays primary
until the transformer beats it on the same frozen unseen holdouts.
