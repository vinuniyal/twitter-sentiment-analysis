import streamlit as st
import joblib
import re

model = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

def clean_text(text):
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'[^A-Za-z\s]', '', text)
    text = text.lower()
    return text

st.title("Twitter Sentiment Analyzer")
st.write("Enter any text below to check its sentiment")

user_input = st.text_area("Your text:")

if st.button("Analyze"):
    cleaned = clean_text(user_input)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    
    if prediction == 4:
        st.success("Positive sentiment! 😊")
    else:
        st.error("Negative sentiment 😞")