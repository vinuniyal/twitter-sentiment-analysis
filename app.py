from pathlib import Path
import os
import re

import joblib
import requests
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
XQUIK_SEARCH_URL = "https://xquik.com/api/v1/x/tweets/search"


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


def get_xquik_api_key():
    return os.getenv("XQUIK_API_KEY", "").strip()


def extract_tweets(payload):
    if not isinstance(payload, dict):
        return []
    tweets = payload.get("tweets")
    if not isinstance(tweets, list):
        return []
    return [tweet for tweet in tweets if isinstance(tweet, dict)]


def fetch_xquik_posts(query, limit, api_key):
    response = requests.get(
        XQUIK_SEARCH_URL,
        headers={"x-api-key": api_key},
        params={"q": query, "limit": limit},
        timeout=15,
    )
    response.raise_for_status()
    return extract_tweets(response.json())[:limit]


model, vectorizer = load_artifacts()

st.title("Twitter Sentiment Analyzer")
st.write("Enter text or use Xquik search to classify recent public posts.")

user_input = st.text_area("Your text:")

if st.button("Analyze"):
    sentiment = predict_sentiment(user_input, model, vectorizer)
    if sentiment is None:
        st.warning("Enter text before analyzing sentiment.")
    elif sentiment == "Positive":
        st.success("Positive sentiment! 😊")
    else:
        st.error("Negative sentiment 😞")

st.sidebar.header("Xquik Search")
xquik_query = st.sidebar.text_input("Search query", placeholder="launch OR product")
xquik_limit = st.sidebar.slider("Posts to classify", 1, 20, 5)
xquik_key = get_xquik_api_key()

if st.sidebar.button("Fetch from Xquik"):
    if not xquik_key:
        st.sidebar.warning("Set XQUIK_API_KEY before searching.")
    elif not xquik_query.strip():
        st.sidebar.warning("Enter a search query first.")
    else:
        try:
            posts = fetch_xquik_posts(
                xquik_query.strip(),
                xquik_limit,
                xquik_key,
            )
        except requests.Timeout:
            st.sidebar.error("Xquik search timed out. Try again.")
        except (requests.RequestException, ValueError):
            st.sidebar.error("Xquik search failed. Check the API key and query.")
        else:
            rows = []
            for post in posts:
                text = str(post.get("text") or "")
                rows.append(
                    {
                        "text": text,
                        "sentiment": (
                            predict_sentiment(text, model, vectorizer) or "Unknown"
                        ),
                        "created_at": post.get("createdAt") or "",
                        "url": post.get("url") or "",
                    }
                )
            if rows:
                st.subheader("Xquik Search Results")
                st.dataframe(rows, use_container_width=True)
            else:
                st.info("Xquik returned no posts for that query.")
