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