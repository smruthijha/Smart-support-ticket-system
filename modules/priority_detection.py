HIGH_TERMS = {
    "urgent", "immediately", "critical", "cannot access", "not working",
    "security breach", "unauthorized", "fraud", "charged twice", "blocked"
}
MEDIUM_TERMS = {
    "error", "failed", "delay", "refund", "crashed", "damaged",
    "incorrect", "missing", "problem", "issue"
}

def predict_priority(text: str) -> tuple[str, str]:
    value = str(text or "").lower()
    if any(term in value for term in HIGH_TERMS):
        return "High", "Urgency or account-impact keyword detected"
    if any(term in value for term in MEDIUM_TERMS):
        return "Medium", "Problem or service-disruption keyword detected"
    return "Low", "No high-urgency keyword detected"
