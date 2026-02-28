import joblib
import nltk
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
nltk.download("stopwords")
nltk.download("punkt")
model = joblib.load("D:/Sentiment Analysis/models/sentiment_model.pkl")
vectorizer = joblib.load("D:/Sentiment Analysis/models/tfidf_vectorizer.pkl")
def preprocess_text(text):
    text = text.lower()
    text = re.sub(f"[{string.punctuation}]", "", text)  # Remove punctuation
    tokens = nltk.word_tokenize(text)
    stopwords = set(nltk.corpus.stopwords.words("english"))
    tokens = [word for word in tokens if word not in stopwords]
    return " ".join(tokens)
def predict_sentiment(text):
    cleaned_text = preprocess_text(text)
    if not cleaned_text.strip():
        return "neutral"      
    text_vector = vectorizer.transform([cleaned_text])
    prediction = model.predict(text_vector)[0]
    return prediction
test_texts = [
    "I love this product, it's fantastic!",
    "Worst service ever, I am very disappointed.",
    "It's okay, nothing too great.",
    "Amazing quality! Highly recommended.",
    ""
]
for text in test_texts:
    sentiment = predict_sentiment(text)
    print(f"Text: {text}  ➡  Sentiment: {sentiment}")
