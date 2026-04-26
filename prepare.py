"""
prepare.py — Стадия подготовки данных.
Читает сырой CSV, разбивает на train/test, сохраняет в data/processed/.
"""
import os
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split

# Загрузка параметров
with open("params.yaml", "r") as f:
    params = yaml.safe_load(f)

split_ratio = params["prepare"]["split_ratio"]
random_state = params["prepare"]["random_state"]

# Чтение данных
df = pd.read_csv("data/raw/iris.csv")

# Базовая очистка
df.dropna(inplace=True)
df.columns = [c.strip().lower().replace(".", "_") for c in df.columns]

# Переименование целевого столбца если нужно
if "variety" in df.columns:
    df.rename(columns={"variety": "target"}, inplace=True)

# Кодирование целевого класса
df["target"] = df["target"].astype("category").cat.codes

# Сплит
train_df, test_df = train_test_split(
    df, test_size=split_ratio, random_state=random_state, stratify=df["target"]
)

# Сохранение
os.makedirs("data/processed", exist_ok=True)
train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")
print("Классы:", df["target"].value_counts().to_dict())
