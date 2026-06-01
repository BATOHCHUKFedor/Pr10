import pandas as pd

df = pd.read_csv('prepared_reviews.csv')
print(f"Размер: {df.shape}")
print(f"\nКолонки: {df.columns.tolist()}")
print(f"\nОценки: {df['оценка'].value_counts().sort_index()}")
print(f"\nПропуски:\n{df.isnull().sum()}")
print(f"\nПримеры текста:\n{df['текст'].head(3)}")