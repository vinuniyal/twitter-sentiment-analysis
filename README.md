# Twitter Sentiment Analysis & Live Dashboard

A complete end-to-end NLP project that classifies tweet sentiment (positive/negative) using classical machine learning, deployed as an interactive Streamlit web app.

<img width="1917" height="982" alt="Screenshot 2026-06-30 135032" src="https://github.com/user-attachments/assets/57d69346-5886-4650-8f81-6d6593455ba7" />
<img width="1842" height="973" alt="Screenshot 2026-06-30 135054" src="https://github.com/user-attachments/assets/3a1b6e5b-3e0a-4449-9cf9-c146e74b44f4" />



---

## Overview

This project builds a binary sentiment classifier trained on 1.6 million real tweets, and wraps it in a live dashboard where anyone can type text and instantly see the predicted sentiment. The goal was to practice and demonstrate a full data science workflow — from raw, messy real-world data to a deployed, usable product.

---

## Dataset

- **Source:** [Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140) (Kaggle)
- **Size:** 1,600,000 tweets
- **Labels:** Binary — `0` (negative), `4` (positive)
- **Balance:** Perfectly balanced — 800,000 negative, 800,000 positive

---

## Approach

### 1. Data Cleaning
Raw tweets contain noise that doesn't carry sentiment — URLs, @mentions, hashtags symbols, punctuation, and inconsistent casing. Used regex (`re`) to strip these out and lowercase all text for consistency.

### 2. Stopword Removal
Used NLTK to tokenize text and remove common low-information words (`is`, `the`, `a`, etc.), reducing noise before vectorization.

### 3. Feature Engineering (TF-IDF)
Converted cleaned text into numerical features using **TF-IDF vectorization**, including both unigrams and bigrams (`ngram_range=(1,2)`) to partially capture context like negation (e.g., "not good"). Limited to the top 20,000 features for computational efficiency.

### 4. Model Training & Comparison
Trained and compared two classical models:

| Model | Accuracy |
|---|---|
| Logistic Regression | **78.9%** |
| Multinomial Naive Bayes | 77.0% |

Logistic Regression was selected as the final model based on higher accuracy.

### 5. Evaluation
Beyond accuracy, generated a confusion matrix to understand error patterns:

| | Predicted Negative | Predicted Positive |
|---|---|---|
| **Actual Negative** | 122,477 | 37,017 |
| **Actual Positive** | 30,393 | 130,113 |

The model shows a slightly higher rate of false positives (negative tweets misclassified as positive) than false negatives — suggesting it may under-detect certain forms of negative sentiment, such as subtle criticism or negation.

### 6. Deployment
Saved the trained model and vectorizer using `joblib`, and built a lightweight **Streamlit** web app that takes user-entered text, cleans it using the same preprocessing pipeline, and returns a live sentiment prediction. The app can also classify up to 20 recent public posts from an optional Xquik tweet search when `XQUIK_API_KEY` is set in the environment.

---

## Known Limitations

Manual testing on edge cases surfaced some honest limitations of a TF-IDF + classical ML approach:

- **No neutral class** — the model is forced to choose positive or negative even for genuinely neutral text (e.g., factual statements), since it was only trained on two classes.
- **Negation handling is inconsistent** — phrases like *"not good at all"* were sometimes misclassified as positive, since bag-of-words/n-gram methods don't fully capture grammatical negation.
- **Sarcasm is not understood** — the model occasionally gets sarcastic text "right" by coincidence (matching surface-level negative words) without actually detecting sarcasm as a concept.
- **Mixed-sentiment sentences** (e.g., *"food was great but service was terrible"*) are resolved by whichever sentiment signal is stronger, not by genuine reasoning about both clauses.

These are documented as a deliberate part of the analysis rather than hidden — understanding *why* a model fails is as valuable as the accuracy number itself.

---

## Future Improvements

- Add a neutral class using a more granular labeled dataset
- Experiment with context-aware models (e.g., DistilBERT) to better handle negation and sarcasm
- Add prediction confidence scores to the dashboard
- Add richer charts for Xquik search batches
- Expand to multi-language support

---

## Tech Stack

`Python` · `pandas` · `NLTK` · `scikit-learn` · `Streamlit` · `joblib` · `matplotlib` / `seaborn`

---

## How to Run Locally

```bash
# Clone the repository
git clone <your-repo-link>
cd <repo-folder>

# Install dependencies
pip install -r requirements.txt

# Run the dashboard
streamlit run app.py
```

Optional Xquik search:

```bash
export XQUIK_API_KEY="<your-api-key>"
streamlit run app.py
```

The search button makes a live API request and may consume account credits. See
the [Xquik API documentation](https://docs.xquik.com/api-reference/overview)
for current authentication, limits, and response details.

---

## Project Structure

```
├── app.py                      # Streamlit dashboard
├── sentiment_model.pkl         # Trained Logistic Regression model
├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
├── notebook.ipynb              # Full data cleaning, training & evaluation workflow
├── README.md
└── requirements.txt
```

---

## Author

Vinayak Uniyal — Final-year B.Tech (CSIT) student, building toward a career in Data Science.
