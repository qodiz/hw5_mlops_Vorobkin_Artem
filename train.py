"""
train.py — Стадия обучения модели.
Обучает RandomForestClassifier, логирует параметры/метрики/артефакты в MLflow.
"""
import os
import yaml
import pickle
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

# Загрузка параметров
with open("params.yaml", "r") as f:
    params = yaml.safe_load(f)

train_params = params["train"]
model_name   = train_params["model"]
n_estimators = train_params["n_estimators"]
max_depth    = train_params["max_depth"]
random_state = train_params["random_state"]

# Данные
train_df = pd.read_csv("data/processed/train.csv")
test_df  = pd.read_csv("data/processed/test.csv")

X_train = train_df.drop(columns=["target"])
y_train = train_df["target"]
X_test  = test_df.drop(columns=["target"])
y_test  = test_df["target"]

# MLflow
mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
mlflow.set_tracking_uri(mlflow_uri)
mlflow.set_experiment("iris_classification")

with mlflow.start_run(run_name=f"{model_name}_run"):
    # Логирование параметров
    mlflow.log_param("model", model_name)
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("random_state", random_state)

    # Обучение
    if model_name == "RandomForestClassifier":
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )
    else:
        model = LogisticRegression(
            max_iter=500, random_state=random_state
        )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Метрики
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="macro")

    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_macro", f1)

    print(f"Accuracy: {acc:.4f}")
    print(f"F1 (macro): {f1:.4f}")
    print(classification_report(y_test, y_pred))

    # Сохранение модели
    os.makedirs("models", exist_ok=True)
    model_path = "models/model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    # Лог модели и артефактов
    mlflow.log_artifact(model_path)
    mlflow.sklearn.log_model(model, artifact_path="sklearn_model")

    # Confusion matrix как артефакт
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", ax=ax, cmap="Blues")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    cm_path = "models/confusion_matrix.png"
    fig.savefig(cm_path, bbox_inches="tight")
    plt.close()
    mlflow.log_artifact(cm_path)

    print(f"\nМодель сохранена: {model_path}")
    print(f"MLflow run id: {mlflow.active_run().info.run_id}")
