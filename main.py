import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# 1. Загрузить данные
# Предполагаем, что файл train.csv находится в той же папке, что и скрипт
df = pd.read_csv('train.csv')

# 2. Вывести данные на экран
print("--- Первые 5 строк датасета ---")
print(df.head())
print("\n" + "="*50 + "\n")

# 3. Получить количество пропущенных значений для каждого столбца
print("--- Пропущенные значения до обработки ---")
print(df.isnull().sum())
print("\n" + "="*50 + "\n")

# 4. Заполнить пропущенные значения
# Для числовых столбцов используем медиану, для категориальных — моду

# Числовые признаки
num_cols = df.select_dtypes(include=['float64', 'int64']).columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Категориальные признаки (включая логические)
cat_cols = df.select_dtypes(include=['object', 'bool']).columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Проверка, что пропусков не осталось
print("--- Пропущенные значения после заполнения ---")
print(df.isnull().sum())
print("\n" + "="*50 + "\n")

# 5. Провести нормализацию данных
# Нормализуем только числовые признаки в диапазон [0, 1]
scaler = MinMaxScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

print("--- Данные после нормализации (первые 5 строк числовых колонок) ---")
print(df[num_cols].head())
print("\n" + "="*50 + "\n")

# 6. Преобразование категориальных данных (One-Hot Encoding)
# Перед OHE удалим колонки с именами и ID, так как они уникальны и не несут пользы для модели
cols_to_drop = ['PassengerId', 'Name', 'Cabin']
df_cleaned = df.drop(columns=cols_to_drop)

# Применяем One-Hot Encoding для оставшихся категориальных признаков
df_final = pd.get_dummies(df_cleaned, columns=['HomePlanet', 'CryoSleep', 'Destination', 'VIP'])

print("--- Вид датасета после One-Hot Encoding ---")
print(df_final.head())
print("\n" + "="*50 + "\n")

# 7. Сохранение обработанных данных
df_final.to_csv("processed_spaceship_titanic.csv", index=False)
print("Файл 'processed_spaceship_titanic.csv' успешно сохранен!")