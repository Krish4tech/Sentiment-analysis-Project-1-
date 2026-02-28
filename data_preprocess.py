import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
nltk.download('stopwords')
nltk.download('punkt')
df = pd.read_csv("D:/Sentiment Analysis/data/raw_data.csv")
def preprocess_text(text):
    text = text.lower()  
    text = re.sub(r'[^\w\s]', '', text)  
    words = word_tokenize(text)  
    words = [word for word in words if word not in stopwords.words('english')] 
    return " ".join(words)
df['cleaned_text'] = df['text'].apply(preprocess_text)
df.to_csv("D:/Sentiment Analysis/data/processed_data.csv", index=False)
print("✅ Data preprocessing complete! Cleaned data saved to processed_data.csv")
