import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.text_analyzer import load_models, analyse

st.set_page_config(page_title="Multilingual Text Classifier", page_icon="🌐")


@st.cache_resource
def get_models():
    return load_models()


models = get_models()
TOPIC_LOW = 0.35        # 7 classes: random guess = 14%
SENTIMENT_LOW = 0.60    # 2 classes: random guess = 50%

st.title("Multilingual Text Classifier")
st.write("Detect the language, topic and sentiment of Sinhala, Tamil or English text.")

text = st.text_area("Enter text", height=150)

if st.button("Analyse"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        result = analyse(text, models)

        col1, col2, col3 = st.columns(3)
        col1.metric("Language", result["language"])

        col2.metric("Topic", result["topic"])
        col2.caption(f"{result['topic_confidence']:.0%} confidence")
        if result["topic_confidence"] < TOPIC_LOW:
            col2.caption("⚠️ Low confidence: this text may not fit the training topics")

        col3.metric("Sentiment", result["sentiment"])
        col3.caption(f"{result['sentiment_confidence']:.0%} confidence")
        if result["sentiment_confidence"] < SENTIMENT_LOW:
            col3.caption("⚠️ Low confidence: treat this prediction with caution")