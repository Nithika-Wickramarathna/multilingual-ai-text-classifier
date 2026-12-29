import sys
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.text_analyzer import load_models, analyse, analyse_many, explain_sentiment

st.set_page_config(page_title="Multilingual Text Classifier", page_icon="🌐", layout="centered")

TOPIC_LOW = 0.35        # 7 classes: random guess = 14%
SENTIMENT_LOW = 0.60    # 2 classes: random guess = 50%
MAX_ROWS = 1000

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


def clear_batch():
    st.session_state.pop("batch_results", None)


def highlight(contributions):
    max_abs = max((abs(c) for _, c in contributions), default=0) or 1
    pieces = []
    for word, c in contributions:
        strength = abs(c) / max_abs
        if strength < 0.15:
            style = "padding: 2px 4px;"
        else:
            rgb = "20, 184, 166" if c > 0 else "239, 68, 68"
            style = (f"background: rgba({rgb}, {0.15 + 0.6 * strength:.2f}); "
                     "padding: 2px 4px; border-radius: 4px;")
        pieces.append(f'<span style="{style}">{escape(word)}</span>')
    return " ".join(pieces)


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
- **Explanation:** each word is removed in turn to measure how much it changes the sentiment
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

# ---------- Header ----------
st.markdown(
    """
<style>
.hero { padding: 1.5rem 0 1rem; }
.hero h1 {
    font-size: 2.6rem; font-weight: 800; margin-bottom: 0.3rem;
    background: linear-gradient(90deg, #14B8A6, #6366F1);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { font-size: 1.1rem; opacity: 0.8; margin-bottom: 0.8rem; }
.badges span {
    display: inline-block; padding: 0.25rem 0.8rem; margin-right: 0.4rem;
    border-radius: 999px; border: 1px solid rgba(20, 184, 166, 0.5); font-size: 0.85rem;
}
.explained { line-height: 2.2; font-size: 1.05rem; }
</style>

<div class="hero">
    <h1>Multilingual Text Classifier</h1>
    <p>Detect the language, topic and sentiment of Sinhala, Tamil and English text.</p>
    <div class="badges"><span>සිංහල</span><span>தமிழ்</span><span>English</span></div>
</div>
""",
    unsafe_allow_html=True,
)

single_tab, batch_tab = st.tabs(["✍️ Single text", "📄 CSV file"])

# ---------- Tab 1: single text ----------
with single_tab:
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

            with st.container(border=True):
                st.markdown("**Why this sentiment?**")
                sentiment_model = models[("sentiment", result["language"])]
                contributions = explain_sentiment(text, sentiment_model)
                st.markdown(f'<div class="explained">{highlight(contributions)}</div>',
                            unsafe_allow_html=True)
                st.caption("🟩 Teal words pushed towards **Positive** · "
                           "🟥 Red words pushed towards **Negative** · "
                           "Stronger colour = bigger effect")

# ---------- Tab 2: CSV file ----------
with batch_tab:
    st.write(f"Upload a CSV with a column of text (up to {MAX_ROWS:,} rows).")
    st.caption("Tip: in Excel, use **Save As → CSV UTF-8** so Sinhala and Tamil are saved correctly.")

    uploaded = st.file_uploader("Choose a CSV file", type="csv", on_change=clear_batch)

    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded, encoding="utf-8-sig")
        except UnicodeDecodeError:
            batch = None
            st.error("Couldn't read the file. In Excel, use Save As → **CSV UTF-8**, then try again.")

        if batch is not None and batch.empty:
            st.warning("The file has no rows.")
        elif batch is not None:
            column = st.selectbox("Which column contains the text?", batch.columns)

            if st.button("Analyse file", type="primary"):
                batch = batch.head(MAX_ROWS).reset_index(drop=True)
                with st.spinner(f"Analysing {len(batch)} rows..."):
                    predictions = analyse_many(batch[column], models)
                st.session_state.batch_results = pd.concat([batch, predictions], axis=1)

    if "batch_results" in st.session_state:
        results = st.session_state.batch_results
        st.success(f"Analysed {len(results)} rows.")

        c1, c2 = st.columns(2)
        with c1.container(border=True):
            st.markdown("**Sentiment**")
            st.bar_chart(results["sentiment"].value_counts())
        with c2.container(border=True):
            st.markdown("**Language**")
            st.bar_chart(results["language"].value_counts())

        st.dataframe(results, hide_index=True)
        st.download_button(
            "⬇️ Download results as CSV",
            data=results.to_csv(index=False).encode("utf-8-sig"),
            file_name="analysis_results.csv",
            mime="text/csv",
        )

st.divider()
st.caption("Built by Nithika Wickramarathna · "
           "[GitHub](https://github.com/Nithika-Wickramarathna/multilingual-ai-text-classifier)")