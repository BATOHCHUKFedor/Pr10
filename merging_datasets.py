import pandas as pd

# Загружаем датасеты
reviews_df = pd.read_csv('reviews_1250-end_masked.csv')
product_df = pd.read_csv('product_info.csv')

# Переименовываем колонки в reviews для удобства (убираем лишние пробелы)
reviews_df.columns = reviews_df.columns.str.strip()
product_df.columns = product_df.columns.str.strip()

# Объединяем по product_id (left join, чтобы сохранить все отзывы)
merged_df = reviews_df.merge(
    product_df[['product_id', 'product_name', 'brand_name']],
    on='product_id',
    how='left'
)

# Создаем финальный датасет с нужными полями
final_df = pd.DataFrame({
    'текст': merged_df['review_text'],
    'оценка': merged_df['rating'],
    'товар': merged_df['product_name_y'],  # из product_df
    'дата': pd.to_datetime(merged_df['submission_time']),
    'пользователь': merged_df['Unnamed: 0']  # используем индекс как ID пользователя
})

# Убираем строки где нет текста отзыва
final_df = final_df.dropna(subset=['текст'])

# Проверяем результат
print(f"Итоговый размер датасета: {final_df.shape}")
print("\nПервые 5 строк:")
print(final_df.head())
print("\nИнформация о данных:")
print(final_df.info())
print("\nПропущенные значения:")
print(final_df.isnull().sum())

# Сохраняем для дальнейшей работы
final_df.to_csv('prepared_reviews.csv', index=False)
print("\nДанные сохранены в 'prepared_reviews.csv'")