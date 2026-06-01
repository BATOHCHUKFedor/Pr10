from flask import Flask, render_template, request, jsonify, make_response
import pickle
import re
import uuid
import os
import io
import base64
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wordcloud import WordCloud

from database import (add_review, get_product_stats, get_all_text,
                      get_rating_distribution, get_daily_stats)
from recommender import recommend

BASE_DIR = os.path.dirname(__file__)
vec_path = os.path.join(BASE_DIR, 'models', 'tfidf_vectorizer.pkl')
model_path = os.path.join(BASE_DIR, 'models', 'sentiment_model.pkl')

with open(vec_path, 'rb') as f:
    vectorizer = pickle.load(f)

with open(model_path, 'rb') as f:
    model = pickle.load(f)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def predict(text):
    clean = clean_text(text)
    vec = vectorizer.transform([clean])
    proba = model.predict_proba(vec)[0]
    pred = model.predict(vec)[0]
    sentiment = 'позитивный' if pred == 1 else 'негативный'
    confidence = float(max(proba) * 100)
    return sentiment, round(confidence, 1)


def generate_wordcloud():
    text = get_all_text()
    if not text:
        return ''

    wordcloud = WordCloud(
        width=600, height=300,
        background_color='white',
        max_words=80,
        colormap='viridis'
    ).generate(text)

    img = io.BytesIO()
    wordcloud.to_image().save(img, format='PNG')
    img.seek(0)
    return base64.b64encode(img.getvalue()).decode()


def generate_rating_chart():
    dist = get_rating_distribution()
    if not dist:
        return ''

    fig, ax = plt.subplots(figsize=(6, 4))
    ratings = sorted(dist.keys())
    counts = [dist[r] for r in ratings]

    colors = ['#ff4444', '#ff8800', '#ffcc00', '#99cc00', '#00cc44']
    ax.bar(ratings, counts, color=colors[:len(ratings)])
    ax.set_title('Распределение оценок')
    ax.set_xlabel('Оценка')
    ax.set_ylabel('Количество')
    ax.set_xticks(ratings)

    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    plt.close()
    return base64.b64encode(img.getvalue()).decode()


def generate_daily_chart():
    df = get_daily_stats()
    if df.empty:
        return ''

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df['date'], df['count'], marker='o', color='#6c5ce7', linewidth=2)
    ax.set_title('Динамика отзывов по дням')
    ax.set_xlabel('Дата')
    ax.set_ylabel('Количество отзывов')
    ax.tick_params(axis='x', rotation=45)

    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    plt.close()
    return base64.b64encode(img.getvalue()).decode()


app = Flask(__name__)


@app.route('/')
def index():
    user_id = request.cookies.get('user_id')
    if not user_id:
        user_id = str(uuid.uuid4())

    recs = recommend(user_id, 5)

    resp = make_response(render_template('index.html', recommendations=recs))
    if not request.cookies.get('user_id'):
        resp.set_cookie('user_id', user_id, max_age=365 * 24 * 60 * 60)

    return resp


@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    text = data['text']
    rating = int(data['rating'])
    product = data['product']
    user_id = request.cookies.get('user_id', 'anonymous')

    sentiment, confidence = predict(text)
    add_review(user_id, product, text, rating, sentiment, confidence)

    return jsonify({'sentiment': sentiment, 'confidence': confidence})


@app.route('/stats')
def stats():
    products = get_product_stats()
    wordcloud = generate_wordcloud()
    rating_chart = generate_rating_chart()
    daily_chart = generate_daily_chart()

    return render_template('stats.html',
                           products=products.to_dict('records'),
                           wordcloud=wordcloud,
                           rating_chart=rating_chart,
                           daily_chart=daily_chart
                           )


@app.route('/recommendations')
def recommendations_page():
    user_id = request.cookies.get('user_id', 'anonymous')
    recs = recommend(user_id, 10)
    return render_template('recommendations.html', recommendations=recs)


if __name__ == '__main__':
    print("http://127.0.0.1:5000")
    app.run(debug=True)