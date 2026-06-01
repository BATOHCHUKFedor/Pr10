import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score)

import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'DejaVu Sans'

df = pd.read_csv('prepared_reviews.csv')
df['дата'] = pd.to_datetime(df['дата'])

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Zа-яА-Я\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


df['clean_text'] = df['текст'].apply(clean_text)

df['sentiment'] = df['оценка'].apply(lambda x: 1 if x >= 4 else 0)
df['sentiment_label'] = df['sentiment'].map({1: 'позитивный', 0: 'негативный'})

print(f"\nРаспределение тональности:")
print(df['sentiment_label'].value_counts())
print(f"Позитивных: {df['sentiment'].sum() / len(df) * 100:.1f}%")

X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'],
    df['sentiment'],
    test_size=0.2,
    random_state=42,
    stratify=df['sentiment']
)

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words='english'
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
}

results = {}
for name, model in models.items():
    print(f"\nОбучаем {name}...")
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)

    results[name] = {
        'model': model,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'y_pred': y_pred
    }

metrics_df = pd.DataFrame({
    'Accuracy': {k: v['accuracy'] for k, v in results.items()},
    'Precision': {k: v['precision'] for k, v in results.items()},
    'Recall': {k: v['recall'] for k, v in results.items()},
    'F1-Score': {k: v['f1'] for k, v in results.items()}
})

print("\n" + "=" * 50)
print("МЕТРИКИ МОДЕЛЕЙ")
print("=" * 50)
print(metrics_df.round(3))

best_model_name = metrics_df['F1-Score'].idxmax()
best_model = results[best_model_name]['model']
print(f"\nЛучшая модель: {best_model_name}")
print(f"F1-Score: {results[best_model_name]['f1']:.3f}")

def predict_sentiment(text):
    clean = clean_text(text)
    vec = tfidf.transform([clean])

    proba = best_model.predict_proba(vec)[0]
    pred = best_model.predict(vec)[0]

    sentiment = 'позитивный' if pred == 1 else 'негативный'
    confidence = max(proba) * 100

    return sentiment, confidence

def top_positive_products(n=10):
    product_stats = df.groupby('товар').agg(
        total_reviews=('sentiment', 'count'),
        positive_reviews=('sentiment', 'sum')
    ).reset_index()

    product_stats['positive_ratio'] = (product_stats['positive_reviews'] /
                                       product_stats['total_reviews'] * 100)

    product_stats = product_stats[product_stats['total_reviews'] >= 10]
    return product_stats.nlargest(n, 'positive_ratio')[['товар', 'positive_ratio', 'total_reviews']]


def negative_top_words(n=5):
    neg_texts = ' '.join(df[df['sentiment'] == 0]['clean_text'])

    words = neg_texts.split()
    word_freq = pd.Series(words).value_counts().head(n)

    return word_freq

test_review = "This product is amazing! I love it so much!"
sent, conf = predict_sentiment(test_review)
print(f"\nТестовый отзыв: '{test_review}'")
print(f"Тональность: {sent} (уверенность: {conf:.1f}%)")

print("\nТОП-10 товаров по позитиву:")
print(top_positive_products(10))

print("\nТоп-5 слов в негативных отзывах:")
print(negative_top_words(5))

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Аналитика отзывов', fontsize=16, fontweight='bold')

ax1 = axes[0, 0]
df['оценка'].value_counts().sort_index().plot(kind='bar', ax=ax1, color='steelblue')
ax1.set_title('Распределение оценок')
ax1.set_xlabel('Оценка')
ax1.set_ylabel('Количество')

ax2 = axes[0, 1]
colors = ['#ff6b6b', '#51cf66']
df['sentiment_label'].value_counts().plot(kind='pie', autopct='%1.1f%%', ax=ax2, colors=colors)
ax2.set_title('Позитивные vs Негативные')
ax2.set_ylabel('')

ax3 = axes[0, 2]
daily = df.groupby(df['дата'].dt.date).size()
daily.plot(ax=ax3, marker='o', markersize=3, linewidth=1)
ax3.set_title('Динамика отзывов по дням')
ax3.set_xlabel('Дата')
ax3.set_ylabel('Количество')
ax3.tick_params(axis='x', rotation=45)

ax4 = axes[1, 0]
metrics_df.plot(kind='bar', ax=ax4)
ax4.set_title('Сравнение моделей')
ax4.set_ylabel('Score')
ax4.legend(loc='lower right')
ax4.set_ylim(0, 1.05)

ax5 = axes[1, 1]
all_text = ' '.join(df['clean_text'])
wordcloud = WordCloud(width=400, height=300, background_color='white',
                      max_words=100, colormap='viridis').generate(all_text)
ax5.imshow(wordcloud, interpolation='bilinear')
ax5.axis('off')
ax5.set_title('Облако слов')

ax6 = axes[1, 2]
top_prods = top_positive_products(10)
ax6.barh(range(len(top_prods)), top_prods['positive_ratio'].values, color='green')
ax6.set_yticks(range(len(top_prods)))
ax6.set_yticklabels([p[:30] for p in top_prods['товар'].values], fontsize=8)
ax6.set_title('Топ товаров по позитиву')
ax6.set_xlabel('% Позитивных')
ax6.invert_yaxis()

plt.tight_layout()
plt.savefig('sales_report.png', dpi=150, bbox_inches='tight')
print("\nГрафики сохранены в 'sales_report.png'")