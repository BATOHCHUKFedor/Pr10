import pickle
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import os

os.makedirs('flask_app/models', exist_ok=True)

df = pd.read_csv('prepared_reviews.csv')

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_text'] = df['текст'].apply(clean_text)
df['sentiment'] = df['оценка'].apply(lambda x: 1 if x >= 4 else 0)

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english')
X = tfidf.fit_transform(df['clean_text'])
y = df['sentiment']

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X, y)

with open('flask_app/models/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)

with open('flask_app/models/sentiment_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Модели сохранены в flask_app/models/")