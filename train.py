"""Train an illustrative classifier on the bundled synthetic dataset."""
import csv
from pathlib import Path
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
with (ROOT/'data/jobs.csv').open(encoding='utf-8', newline='') as f:
    rows = list(csv.DictReader(f))
X = [r['text'] for r in rows]; y = [int(r['label']) for r in rows]
xt, xv, yt, yv = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
model = make_pipeline(TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True), LogisticRegression(max_iter=1000, random_state=42))
model.fit(xt, yt)
pred = model.predict(xv)
print('Synthetic holdout only; not a real-world accuracy estimate.')
print(classification_report(yv, pred, labels=[0,1], zero_division=0))
print('Confusion matrix [0,1]:\n', confusion_matrix(yv, pred, labels=[0,1]))
joblib.dump(model, ROOT/'model.joblib')
print('Saved model.joblib')
