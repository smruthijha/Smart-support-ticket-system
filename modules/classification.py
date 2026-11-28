from pathlib import Path
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from modules.preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "support_tickets.csv"
MODEL_PATH = ROOT / "models" / "ticket_classifier.joblib"

def load_dataset():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["text", "category"])
    df["clean_text"] = df["text"].apply(clean_text)
    return df

def train_model():
    df = load_dataset()
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced"))
    ])
    model.fit(df["clean_text"], df["category"])
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model, len(df)

def load_model():
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass
    return train_model()[0]

def predict_ticket(text, model=None):
    model = model or load_model()
    cleaned = clean_text(text)
    if not cleaned.strip():
        return {"category": "General Enquiry", "confidence": 0.0, "probabilities": {}}
    probabilities = model.predict_proba([cleaned])[0]
    classes = model.classes_
    best_index = probabilities.argmax()
    ranked = sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True)
    return {
        "category": str(classes[best_index]),
        "confidence": float(probabilities[best_index]),
        "probabilities": {str(label): float(score) for label, score in ranked}
    }

def evaluate_model():
    df = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["category"], test_size=0.25,
        random_state=42, stratify=df["category"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        "test_size": len(y_test)
    }
