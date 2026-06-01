import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import os

# Путь к файлу относительно этого скрипта
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
csv_path = os.path.join(BASE_DIR, 'prepared_reviews.csv')

df = pd.read_csv(csv_path)

# Строим user-item матрицу
user_item = df.pivot_table(
    index='пользователь',
    columns='товар',
    values='оценка',
    aggfunc='mean'
).fillna(0)

# Похожесть пользователей
user_sim = cosine_similarity(user_item)
user_sim_df = pd.DataFrame(user_sim, index=user_item.index, columns=user_item.index)

# Топ товаров по среднему рейтингу (для новых пользователей)
top_global = df.groupby('товар')['оценка'].agg(['mean', 'count'])
top_global = top_global[top_global['count'] >= 5].sort_values('mean', ascending=False)


def recommend(user_id, n=5):
    """Рекомендации для пользователя"""
    if user_id not in user_item.index:
        # Новый пользователь - даём топ глобальных
        return top_global.head(n).index.tolist()

    # Берём 5 самых похожих пользователей
    similar = user_sim_df[user_id].sort_values(ascending=False)[1:6]

    # Их оценки товаров
    their_ratings = user_item.loc[similar.index].mean().sort_values(ascending=False)

    # Что пользователь уже оценил
    already_rated = user_item.loc[user_id]
    already_rated = already_rated[already_rated > 0].index

    # Убираем оцененное и выдаём топ
    recommendations = their_ratings.drop(already_rated, errors='ignore')

    return recommendations.head(n).index.tolist()