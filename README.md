# 🌐 Multilingual Text Classifier: Sinhala, Tamil and English

A machine learning app that detects the **language**, **topic** and **sentiment** of text written in **Sinhala**, **Tamil** or **English**, the three languages used in Sri Lanka.

**🔗 Live demo:** _it will be added later_

![App screenshot](docs/screenshot.png)

---

## Why this project

Most NLP tools work well in English but poorly in low-resource languages like Sinhala and Tamil. In Sri Lanka, customer reviews, social media posts and public feedback arrive in all three languages, so a system that only understands English misses much of what people say.

This project builds and evaluates one classifier per language for each task, and investigates **why** performance differs between languages.

## Features

- **Language detection** for Sinhala, Tamil and English
- **Topic classification** into 7 topics: science/technology, travel, politics, sports, health, entertainment, geography
- **Sentiment analysis**: Positive or Negative
- **Word-level explanations** showing which words pushed the sentiment each way
- **Confidence scores**, with warnings when the model is unsure
- **CSV upload** to analyse up to 1,000 texts at once and download the results
- Light and dark themes

## Results

Final scores on held-out **test sets**, evaluated once after all model choices were made:

| Language | Topic (macro F1) | Sentiment (macro F1) |
|---|---|---|
| Sinhala | 0.53 | 0.87 |
| Tamil | 0.54 | 0.86 |
| English | 0.53 | 0.88 |

**Language detection:** 1.00 accuracy on native-script text.

All three languages perform at about the same level on both tasks.

## Key findings

### 1. The default tokeniser breaks Sinhala and Tamil
scikit-learn's default tokeniser treats Sinhala and Tamil vowel signs as word boundaries, so words are cut into meaningless fragments (e.g. `මෙම නිෂ්පාදනය ඉතා හොඳයි` → `['දනය', 'ඉත', 'ඳය']`). A custom whitespace-based tokeniser fixed this and improved Sinhala topic classification from **0.36 to 0.45** macro F1 (validation set).

### 2. Character n-grams nearly doubled Tamil topic performance
Tamil is agglutinative: suffixes attach to word roots, so the same word appears in many rare forms (e.g. *பள்ளி*, *பள்ளியில்*, *பள்ளிக்கு*). Word-level TF-IDF treats each form as unrelated. Character n-grams (2–4 characters) let related forms share features:

| Language | Word TF-IDF | Char n-grams |
|---|---|---|
| Sinhala | 0.45 | 0.57 |
| Tamil | **0.27** | **0.49** |
| English | 0.47 | 0.49 |

_(Topic classification, validation macro F1.)_ English barely changed, which is consistent with its words varying less in form.

### 3. Feature choice barely matters for sentiment
For sentiment, word, word+bigram and character features all scored within 0.02 of each other. Sentiment usually depends on a few frequent, strong words ("good", "terrible", "නියමයි"), which any method learns. Topics depend on many rare content words, where character features help most.

### 4. Error analysis (Sinhala sentiment, checked by a native speaker)
A sample of misclassified Sinhala comments showed that most errors are not fixable by better TF-IDF features:

| Error type | Example |
|---|---|
| Negation | *"...විශ්වාස කරන්නේ නෑ"*: "believe" is positive, but **නෑ** ("not") flips it |
| Mixed opinions | Praise and criticism in the same comment |
| Positive topic words, negative opinion | A comment naming a song about a mother's love, then criticising it |
| Idioms and slang | *"අඹ යහළුවෝ"*, short slang insults |

TF-IDF ignores word order, so it cannot model negation or idioms. This points directly to the next improvement (see Future work).

### 5. Different languages fail in different directions
Confusion matrices showed that the Sinhala model tends to miss **positive** comments (many contain negative words), while the Tamil model tends to miss **negative** reviews. The English versions of the same Tamil reviews don't show this bias.

### 6. A perfect score that is genuine
Both the rule-based detector and an ML model reach 1.00 on language detection, because the three scripts don't overlap. Both fail on **romanised** text (Singlish/Tanglish such as *"meka hondai"*), classifying it as English.

## How it works

| Task | Method |
|---|---|
| Language detection | Rule-based: counts characters in the Sinhala (U+0D80–U+0DFF) and Tamil (U+0B80–U+0BFF) Unicode ranges |
| Topic | TF-IDF character n-grams (2–4) + Logistic Regression, one model per language |
| Sentiment | TF-IDF character n-grams (2–4) + Logistic Regression, one model per language |
| Explanations | Leave-one-word-out: each word is removed and the change in Positive probability is measured |

Models were selected on validation sets, then retrained on train + validation and evaluated **once** on test sets.

## Datasets

| Task | Dataset | Languages | Licence |
|---|---|---|---|
| Topic | [SIB-200](https://huggingface.co/datasets/Davlan/sib200) (Adelani et al., 2024): 1,004 sentences, parallel across languages | Sinhala, Tamil, English | CC BY-SA 4.0 |
| Sentiment | [Sinhala news comments](https://huggingface.co/datasets/DGurgurov/sinhala_sa) (from Ranathunga & Liyanage, 2021) | Sinhala | MIT |
| Sentiment | [IndicSentiment](https://huggingface.co/datasets/ai4bharat/IndicSentiment) (AI4Bharat): product reviews, parallel English–Tamil | Tamil, English | CC0 |

**Data checks:** missing values, duplicates and train/test leakage were checked for every dataset. Duplicates in the Sinhala sentiment data were removed, and any test comment also found in training was dropped.

**Note:** Sinhala sentiment data comes from **news comments**, while Tamil and English come from **product reviews**, so Sinhala sentiment scores are not directly comparable to the other two.

## Limitations

- **Native script only.** Romanised Singlish/Tanglish is detected as English.
- **Binary sentiment.** There is no Neutral class, so mixed opinions are forced into Positive or Negative.
- **Negation and sarcasm.** TF-IDF ignores word order, so negations such as *"සතුටු නැහැ"* ("not happy") are often missed, sometimes with high confidence.
- **Domain mismatch.** Sentiment models were trained on reviews and news comments; other text (e.g. sports news) gets low-confidence predictions.
- **Small topic dataset.** SIB-200 has only 701 training sentences per language, and product reviews don't fit its 7 topics.

## Future work

- Fine-tune a multilingual **transformer** (e.g. XLM-RoBERTa) and compare against this TF-IDF baseline, especially on negation
- Add a **Neutral** sentiment class
- Support **romanised** Singlish and Tanglish
- Analyse Tamil sentiment errors to test whether attached negation suffixes (e.g. *-இல்லை*) cause the missed negatives

## Project structure

```text
├── app/
│   └── app.py                  # Streamlit web app
├── src/
│   └── text_analyzer.py        # Language detection, model loading, predictions, explanations
├── models/                     # Trained models (6 .joblib files)
├── notebooks/
│   ├── 01_data_exploration.ipynb      # NLP fundamentals: Bag of Words, TF-IDF
│   ├── 02_dataset_exploration.ipynb   # SIB-200 quality checks and alignment
│   ├── 03_topic_baseline.ipynb        # Tokeniser fix, word vs char n-grams
│   ├── 04_language_detection.ipynb    # Rule-based vs ML detection
│   ├── 05_sentiment_exploration.ipynb # Sentiment data cleaning and splitting
│   ├── 06_sentiment_baseline.ipynb    # Sentiment models and error analysis
│   └── 07_final_models.ipynb          # Final test evaluation and saved models
├── data/
│   └── sample_texts.csv        # Example file for the CSV upload feature
└── requirements.txt
```

## Run it locally

```bash
git clone https://github.com/Nithika-Wickramarathna/multilingual-ai-text-classifier.git
cd multilingual-ai-text-classifier
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app/app.py
```

To reproduce the models, run the notebooks in order (05 creates the processed sentiment data; 07 trains and saves the final models).

## Citations

- Adelani, D. I. et al. (2024). *SIB-200: A Simple, Inclusive, and Big Evaluation Dataset for Topic Classification in 200+ Languages and Dialects.* EACL 2024.
- Ranathunga, S. & Liyanage, I. U. (2021). *Sentiment Analysis of Sinhala News Comments.* ACM Transactions on Asian and Low-Resource Language Information Processing, 20(4).
- AI4Bharat. *IndicSentiment.* Hugging Face: ai4bharat/IndicSentiment.

## Author

**Nithika Wickramarathna**, AI Engineering undergraduate, SLIIT, Sri Lanka

- GitHub: [Nithika-Wickramarathna](https://github.com/Nithika-Wickramarathna)
- LinkedIn: https://www.linkedin.com/in/nithika-wickramarathna-7998682b9/
