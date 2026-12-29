from pathlib import Path
import joblib

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
LANGUAGES = ["Sinhala", "Tamil", "English"]


def detect_language(text):
    si = sum("\u0D80" <= ch <= "\u0DFF" for ch in text)
    ta = sum("\u0B80" <= ch <= "\u0BFF" for ch in text)
    if si == 0 and ta == 0:
        return "English"
    return "Sinhala" if si >= ta else "Tamil"


def load_models():
    return {
        (task, lang): joblib.load(MODELS_DIR / f"{task}_{lang.lower()}.joblib")
        for task in ["topic", "sentiment"]
        for lang in LANGUAGES
    }


def analyse(text, models):
    language = detect_language(text)
    topic_model = models[("topic", language)]
    sentiment_model = models[("sentiment", language)]

    return {
        "language": language,
        "topic": topic_model.predict([text])[0],
        "topic_confidence": topic_model.predict_proba([text]).max(),
        "sentiment": sentiment_model.predict([text])[0],
        "sentiment_confidence": sentiment_model.predict_proba([text]).max(),
    }

def explain_sentiment(text, model, positive_label="Positive", max_words=60):
    words = text.split()[:max_words]
    pos_index = list(model.classes_).index(positive_label)
    base = model.predict_proba([" ".join(words)])[0][pos_index]

    contributions = []
    for i, word in enumerate(words):
        without = " ".join(words[:i] + words[i + 1:])
        p = model.predict_proba([without])[0][pos_index]
        contributions.append((word, base - p))
    return contributions

def analyse_many(texts, models):
    import pandas as pd

    rows = []
    for text in texts:
        text = "" if pd.isna(text) else str(text)
        if not text.strip():
            rows.append({})
            continue
        r = analyse(text, models)
        rows.append({
            "language": r["language"],
            "topic": r["topic"],
            "topic_confidence": round(float(r["topic_confidence"]), 2),
            "sentiment": r["sentiment"],
            "sentiment_confidence": round(float(r["sentiment_confidence"]), 2),
        })
    return pd.DataFrame(rows, columns=["language", "topic", "topic_confidence",
                                       "sentiment", "sentiment_confidence"])