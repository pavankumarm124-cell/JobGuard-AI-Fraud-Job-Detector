"""Explainable job-ad screening. Scores are heuristics, not probabilities."""
import re
from pathlib import Path

# Each rule contributes at most once, regardless of repetition.
RULES = [
 ('Upfront payment', r'\b(?:registration|joining|processing|training|application|security|placement)\s+(?:fee|fees|deposit|charges?)\b|\b(?:pay|payment)\s+(?:an?\s+)?(?:upfront|advance|fee|deposit)\b', 30),
 ('Sensitive financial information', r'\b(?:share|send|provide|submit)\b.{0,45}\b(?:otp|bank details|card details|cvv|pin number)\b', 35),
 ('Guaranteed income', r'\b(?:guaranteed|guarantee)\b.{0,30}\b(?:income|earnings|salary|returns)\b|\bearn\s+lakhs?\b', 20),
 ('Urgent pressure', r'\b(?:act now|limited slots|urgent hiring|immediate payment|last chance)\b', 12),
 ('Messaging-only contact', r'\b(?:whatsapp|telegram)\s+only\b|\bcontact\s+(?:us\s+)?(?:only\s+)?(?:on|via)\s+(?:whatsapp|telegram)\b', 18),
 ('No interview / instant offer', r'\b(?:no interview|without (?:an? )?interview|instant job offer)\b', 18),
 ('Unrealistic work promise', r'\b(?:easy money|earn from home daily|no skills required|work from home and earn)\b', 12),
 ('Crypto payment', r'\b(?:pay|payment|deposit)\b.{0,35}\b(?:crypto|bitcoin|usdt)\b', 25),
 ('Personal email address', r'\b[a-z0-9._%+-]+@(?:gmail|yahoo|outlook|hotmail)\.[a-z]{2,}\b', 8),
]

def analyze(text, model=None):
    if not text or not text.strip():
        raise ValueError('Enter a job advertisement first.')
    text = text.strip()
    flags = []
    for name, pattern, weight in RULES:
        match = re.search(pattern, text, re.I | re.S)
        if match:
            flags.append({'reason': name, 'evidence': match.group(0)[:100], 'points': weight})
    score = min(100, sum(f['points'] for f in flags))
    ml = None
    if model is not None:
        ml = float(model.predict_proba([text])[0][list(model.classes_).index(1)])
    # The ML output is displayed separately; it does not change the rule score.
    level = 'High' if score >= 50 else 'Medium' if score >= 20 else 'Low'
    return {'score': score, 'risk': level, 'flags': flags, 'ml_score': ml}

def load_model(path='model.joblib'):
    import joblib
    p = Path(path)
    return joblib.load(p) if p.exists() else None  # Only load trusted local models.
