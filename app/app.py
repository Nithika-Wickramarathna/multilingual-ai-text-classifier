import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.text_analyzer import load_models, analyse

st.set_page_config(page_title="Multilingual Text Classifier", page_icon="🌐", layout="centered")

TOPIC_LOW = 0.35        # 7 classes: random guess = 14%
SENTIMENT_LOW = 0.60    # 2 classes: random guess = 50%

EXAMPLES = {
    "Sinhala example": "මෙම දුරකථනය ඉතා හොඳයි, බැටරිය දිගු කාලයක් පවතිනවා.",
    "Tamil example": "இந்த தொலைபேசி மிகவும் மோசமாக உள்ளது, பேட்டரி விரைவில் தீர்ந்துவிடுகிறது.",
    "English example": "The new hospital will help doctors treat more patients in rural areas.",
}


@st.cache_resource
def get_models():
    return load_models()


def use_example(example_text):
    st.session_state.text = example_text


models = get_models()

# ---------- Sidebar: about the project ----------
with st.sidebar:
    st.header("About")
    st.write(
        "A portfolio project that analyses Sinhala, Tamil and English text "
        "with three tasks: language detection, topic classification and sentiment analysis."
    )

    st.subheader("Test results (macro F1)")
    st.markdown(
        """
| Language | Topic | Sentiment |
|---|---|---|
| Sinhala | 0.53 | 0.87 |
| Tamil | 0.54 | 0.86 |
| English | 0.53 | 0.88 |
"""
    )
    st.caption("Language detection: 1.00 accuracy on native script.")

    st.subheader("How it works")
    st.markdown(
        """
- **Language:** rule-based Unicode script detection
- **Topic & sentiment:** TF-IDF character n-grams + Logistic Regression, one model per language
"""
    )

    st.subheader("Limitations")
    st.markdown(
        """
- Native script only: romanised Singlish/Tanglish is detected as English
- **Topics** (SIB-200): science/technology, travel, politics, sports, health, entertainment, geography
- **Sentiment** is Positive/Negative only, trained on product reviews (Tamil, English) and news comments (Sinhala)
- Text far from these domains gets low-confidence predictions
"""
    )

# ---------- Main page ----------
st.title("🌐 Multilingual Text Classifier")
st.write("Detect the **language**, **topic** and **sentiment** of Sinhala, Tamil or English text.")

st.write("Try an example:")
example_cols = st.columns(len(EXAMPLES))
for col, (label, example_text) in zip(example_cols, EXAMPLES.items()):
    col.button(label, on_click=use_example, args=(example_text,))

text = st.text_area("Enter text", key="text", height=150,
                    placeholder="Type or paste Sinhala, Tamil or English text...")

if st.button("Analyse", type="primary"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        result = analyse(text, models)

        col1, col2, col3 = st.columns(3)

        with col1.container(border=True):
            st.caption("LANGUAGE")
            st.subheader(result["language"])

        with col2.container(border=True):
            st.caption("TOPIC")
            st.subheader(result["topic"].title())
            st.progress(float(result["topic_confidence"]),
                        text=f"{result['topic_confidence']:.0%} confidence")
            if result["topic_confidence"] < TOPIC_LOW:
                st.caption("⚠️ May not fit the training topics")

        with col3.container(border=True):
            st.caption("SENTIMENT")
            icon = "😊" if result["sentiment"] == "Positive" else "😞"
            st.subheader(f"{icon} {result['sentiment']}")
            st.progress(float(result["sentiment_confidence"]),
                        text=f"{result['sentiment_confidence']:.0%} confidence")
            if result["sentiment_confidence"] < SENTIMENT_LOW:
                st.caption("⚠️ Low confidence")

st.divider()
st.caption("Built by Nithika Wickramarathna · "
           "[GitHub](https://github.com/Nithika-Wickramarathna/multilingual-ai-text-classifier)")