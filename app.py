from pathlib import Path
import re

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MAX_CSV_BYTES = 5_000_000
MAX_CSV_ROWS = 500
TEXT_COLUMN_CANDIDATES = (
    "text",
    "tweet",
    "tweet_text",
    "tweettext",
    "full_text",
    "fulltext",
    "content",
    "body",
)


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "sentiment_model.pkl")
    vectorizer = joblib.load(BASE_DIR / "tfidf_vectorizer.pkl")
    return model, vectorizer


def clean_text(text):
    text = re.sub(r"http\S+", "", str(text))
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^A-Za-z\s]", "", text)
    return text.lower().strip()


def predict_sentiment(text, model, vectorizer):
    cleaned = clean_text(text)
    if not cleaned:
        return None
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    return "Positive" if prediction == 4 else "Negative"


def normalize_column_name(column):
    return re.sub(r"[\s-]+", "_", str(column).strip().lower())


def find_text_column(columns):
    normalized_columns = {
        normalize_column_name(column): column
        for column in columns
    }
    for candidate in TEXT_COLUMN_CANDIDATES:
        if candidate in normalized_columns:
            return normalized_columns[candidate]
    return None


def analyze_csv(csv_data, text_column, model, vectorizer):
    results = csv_data.copy()
    cleaned = results[text_column].fillna("").astype(str).map(clean_text)
    results = results.loc[cleaned != ""].head(MAX_CSV_ROWS).copy()
    if results.empty:
        return results

    vectors = vectorizer.transform(results[text_column].astype(str).map(clean_text))
    predictions = model.predict(vectors)
    results["predicted_sentiment"] = [
        "Positive" if prediction == 4 else "Negative"
        for prediction in predictions
    ]
    return results


model, vectorizer = load_artifacts()

st.title("Twitter Sentiment Analyzer")
st.write("Enter text below or upload a CSV to analyze several posts at once.")

user_input = st.text_area("Your text:")

if st.button("Analyze"):
    sentiment = predict_sentiment(user_input, model, vectorizer)
    if sentiment is None:
        st.warning("Enter text before analyzing sentiment.")
    elif sentiment == "Positive":
        st.success("Positive sentiment! 😊")
    else:
        st.error("Negative sentiment 😞")

st.markdown("---")
st.subheader("Analyze Tweets from CSV")
st.write(
    "Upload a CSV with a text column such as text, tweet, tweet_text, "
    "full_text, content, or body."
)

uploaded_file = st.file_uploader("Upload tweet CSV", type=["csv"])

if uploaded_file is not None:
    if getattr(uploaded_file, "size", 0) > MAX_CSV_BYTES:
        st.error("CSV is larger than 5 MB. Upload a smaller file.")
    else:
        try:
            csv_data = pd.read_csv(uploaded_file)
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError):
            st.error("CSV could not be parsed. Upload a valid UTF-8 CSV file.")
        else:
            text_column = find_text_column(csv_data.columns)
            if text_column is None:
                st.error(
                    "CSV must include a text, tweet, tweet_text, full_text, "
                    "content, or body column."
                )
            else:
                results = analyze_csv(csv_data, text_column, model, vectorizer)
                if results.empty:
                    st.warning("CSV does not contain readable tweet text.")
                else:
                    if len(csv_data) > MAX_CSV_ROWS:
                        st.info(f"Analyzed the first {MAX_CSV_ROWS} readable rows.")
                    st.dataframe(
                        results[[text_column, "predicted_sentiment"]],
                        use_container_width=True,
                    )
                    st.download_button(
                        "Download Predictions",
                        results.to_csv(index=False).encode("utf-8"),
                        "tweet_sentiment_predictions.csv",
                        "text/csv",
                    )
