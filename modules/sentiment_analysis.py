POSITIVE = {
    "thanks", "thank", "great", "good", "excellent", "helpful",
    "appreciate", "happy", "resolved", "love"
}
NEGATIVE = {
    "angry", "bad", "terrible", "worst", "frustrated", "unhappy",
    "broken", "failed", "issue", "problem", "urgent", "fraud",
    "wrong", "damaged", "crashed", "slow", "cannot", "unable"
}

def analyze_sentiment(text: str) -> tuple[str, float]:
    words = str(text or "").lower().split()
    pos = sum(word.strip(".,!?") in POSITIVE for word in words)
    neg = sum(word.strip(".,!?") in NEGATIVE for word in words)
    total = pos + neg
    if total == 0 or pos == neg:
        return "Neutral", 0.0
    score = (pos - neg) / total
    return ("Positive" if score > 0 else "Negative"), float(score)
