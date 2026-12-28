# JobGuard — Fraudulent Job Advertisement Finder

A Streamlit demo for screening pasted job advertisements using explainable weighted rules and an optional TF-IDF + logistic regression text classifier. This is a screening aid, not proof of fraud or authenticity.

## Features
- Paste an advertisement or select a sample.
- Detect payment requests, sensitive-data requests, urgency, messaging contacts and other indicators.
- Show matched evidence, weighted rule score and risk band.
- Optional separate ML score; the model is trained locally on synthetic examples.
- No external API or account required. Text is processed by the running app; deployment providers may have their own logging policies.

## Run locally (Windows / macOS / Linux)
Install Python 3.10–3.12, then open a terminal in this folder:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux instead:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

Open the local URL printed in the terminal (usually http://localhost:8501). Training is optional; rules work without a model. Restart the app after training to reload the model.

## Tests
```bash
python -m pytest -q
```

## How it works
1. Normalize input by trimming whitespace; regex rules search case-insensitively.
2. Each matched rule contributes its weight once, capped at 100.
3. Rule score bands: 0–19 low, 20–49 medium, 50–100 high. These are heuristic points, not probabilities.
4. Optional ML: TF-IDF unigrams/bigrams + logistic regression trained on the bundled synthetic CSV. Its score is displayed separately, not combined with the rule score.
5. Training prints a stratified holdout classification report and confusion matrix. Synthetic examples share templates, so the holdout can be overly optimistic and is not a real-world accuracy estimate.

## Dataset
`data/jobs.csv`: `text` and `label` (0 = ordinary synthetic ad, 1 = suspicious synthetic ad). All 110 rows are fabricated for demonstration; not collected or verified real advertisements. For serious use, obtain a licensed, independently labeled real-world dataset, remove duplicates, split by employer/template/time, evaluate precision, recall, F1 and false positives on a held-out set, and test across languages. No live web, domain or employer verification is performed.

## Limitations
Rules can flag legitimate ads (e.g. warnings about scams) and miss scams with different wording. Personal email alone is weak evidence. ML is a toy baseline, not calibrated. Do not use for automatic rejection or accuse an employer based on a score. Avoid entering personal data. Independently verify the company and recruiter; never pay to secure a job or share OTPs.

## Project structure
```
app.py                 Streamlit interface
 detector.py           Rules and scoring (see root file)
train.py               ML training and evaluation
requirements.txt       Dependencies
data/jobs.csv          Synthetic examples
tests/test_detector.py Unit tests
```

## Upload to GitHub
Create an empty repository named `jobguard` on GitHub. In this folder, run:
```bash
git init
git add .
git commit -m "Initial JobGuard project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/jobguard.git
git push -u origin main
```
Replace YOUR_USERNAME with your GitHub username. The generated model and virtual environment are ignored; run training after cloning. Do not commit secrets or personal data.

## Deployment
For a public demo, push this folder to GitHub and create a Streamlit Community Cloud app pointing to `app.py`. Without a trained model it runs rules only; to enable ML, train at startup in your deployment setup or commit a trusted, compatible model after reviewing the .gitignore. Only load model files you trust.
