# SignalLens dataset guide (easy English)

This guide shows how to download the datasets, train the model, and run
the project on your own PC. Follow the steps in order.

## 1. Where the datasets come from

| Language | Dataset | From where |
|---|---|---|
| English | Fake/Real news (old, c. 2016) | GitHub public dataset |
| English | Recent Pakistani + BBC articles (REAL) and Soch Fact Check claims (FAKE) | Public RSS feeds + Soch website |
| English | `GonzaloA/fake_news` — about 40,600 articles | **Hugging Face**: https://huggingface.co/datasets/GonzaloA/fake_news |
| Urdu | Ax-to-Grind Urdu — 10,083 items | GitHub: https://github.com/Sheetal83/Ax-to-Grind-Urdu-Dataset |
| Urdu (tested, not shipped) | Hook and Bait Urdu — 78,409 items | GitHub: https://github.com/Sheetal83/Hook-and-Bait-Urdu |
| Punjabi | FactDrill claims + BBC Punjabi articles | Zenodo + Hugging Face |

Notes in easy words:

- The Hugging Face English dataset is old US news. We use only a small
  balanced part of it (about 7,900 articles) with low weight, so today's
  Pakistani news still matters most. Its page does not state a licence,
  so we never put the raw dataset inside the ZIP.
- Hook and Bait Urdu was downloaded and tested. It made the Urdu test
  score worse (86.3% → about 86.0% or lower), because most items are
  very short headlines and some fake items are translated. So the shipped
  Urdu model does **not** use it. This is honest model selection: we keep
  the model that tests better on unseen data.

## 2. Where files save on your PC

Datasets download automatically into your project folder:

```text
fake-news-detector\
  data\raw\                 <- downloaded datasets save here
    fake_or_real_news.csv
    hf\gonzalo_train.csv    <- Hugging Face English dataset
    hook_bait\*.xlsx        <- Hook and Bait Urdu files
  models\                   <- trained model files save here
    model.pkl  vectorizer.pkl  metrics.json
    ur_model.pkl  pa_model.pkl
```

Raw datasets are **not** inside the ZIP. That keeps the ZIP small.
The training command downloads them again on your PC.

## 3. Commands: download + train

Open PowerShell in the project folder, then copy-paste one block:

```powershell
cd F:\Adeeb_lab_Technology\fake-news-detector
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.hf_data
python -m src.train
python -m src.train_multilingual
```

What each line does:

1. `cd ...` — go inside the project folder.
2. `Activate.ps1` — turn on the project Python environment.
3. `pip install ...` — install needed libraries (first time only).
4. `python -m src.hf_data` — download Hugging Face + Hook and Bait
   datasets into `data\raw\`.
5. `python -m src.train` — train the English model. It downloads any
   missing dataset itself, tests on unseen current news, and saves
   `models\model.pkl`.
6. `python -m src.train_multilingual` — train Urdu + Punjabi models.

To download fresh copies of the Hugging Face datasets and retrain:

```powershell
python -m src.train --refresh-hf
```

Training takes a few minutes. Do not close PowerShell while it runs.

## 4. Command: run the app

```powershell
cd F:\Adeeb_lab_Technology\fake-news-detector
.venv\Scripts\Activate.ps1
$env:PORT = "5009"
python app.py
```

Then open in Chrome: **http://127.0.0.1:5009/** and press **Ctrl+F5**.
Keep PowerShell open while you use the website.

## 5. How to check the result

1. On the home page, the top badge must read **ENGLISH · URDU · PUNJABI**.
2. Click **Try a real-style example** → **Check News** → result should
   say Real News.
3. Click **Try an Urdu example** → **Check News** → result should say
   Real News and show the language as Urdu.
4. Click **Paste link**, paste a Geo or ARY article link, click
   **Fetch & Check Link** → result shows verdict + source name.
5. Scroll to **How well it does** — this table shows the honest test
   scores on unseen stories. Full numbers are in `models\metrics.json`
   and `reports\`.

If a website gives HTTP 429, that website blocked automatic reading.
It is not a project error: copy the article text and use Paste text.
