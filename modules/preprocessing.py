import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def clean_text(text: str) -> str:
    """Normalize ticket text for classical NLP models."""
    text = str(text or "").lower()
    text = re.sub(r"https?://\\S+|www\\.\\S+", " ", text)
    text = re.sub(r"[^a-z0-9\\s]", " ", text)
    tokens = [word for word in text.split() if word not in ENGLISH_STOP_WORDS and len(word) > 1]
    return " ".join(tokens)
