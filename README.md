# HW5 MLOps — Обеспечение воспроизводимости эксперимента

## Цель проекта

Построить минимальный, но полноценный MLOps-контур для классификации датасета Iris, обеспечивающий:
- воспроизводимость экспериментов (DVC + фиксированный random_state);
- версионирование данных (DVC, данные не в Git);
- трекинг экспериментов (MLflow — параметры, метрики, артефакты);
- хранилище признаков (Feast).

## Структура проекта

```
├── data/
│   ├── raw/iris.csv          # версионируется через DVC (не в Git)
│   └── processed/            # результат стадии prepare
├── src/
│   ├── prepare.py            # стадия подготовки данных
│   └── train.py              # стадия обучения + MLflow-логирование
├── models/
│   ├── model.pkl             # обученная модель (DVC artifact)
│   └── confusion_matrix.png  # артефакт MLflow
├── dvc.yaml                  # описание пайплайна
├── params.yaml               # гиперпараметры
├── feature_store.yaml        # конфигурация Feast
├── requirements.txt          # зависимости
└── README.md
```

## Как запустить

```bash
# 1. Клонируем репозиторий
git clone https://github.com/<username>/hw5_mlops_Фамилия_Имя
cd hw5_mlops_Фамилия_Имя

# 2. Устанавливаем зависимости
pip install -r requirements.txt

# 3. Подтягиваем данные из DVC-хранилища
dvc pull

# 4. Воспроизводим пайплайн (prepare → train)
dvc repro

# 5. Запускаем MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Краткое описание пайплайна

| Стадия | Скрипт | Вход | Выход |
|--------|--------|------|-------|
| `prepare` | `src/prepare.py` | `data/raw/iris.csv` | `data/processed/train.csv`, `test.csv` |
| `train` | `src/train.py` | `data/processed/*.csv` | `models/model.pkl`, `confusion_matrix.png` |

Параметры управляются через `params.yaml` (split_ratio, n_estimators, random_state и др.).

## Где смотреть MLflow UI

После запуска `mlflow ui --backend-store-uri sqlite:///mlflow.db` откройте браузер:

```
http://localhost:5000
```

Эксперимент называется **`iris_classification`**. В каждом run залогированы:
- параметры: `model`, `n_estimators`, `max_depth`, `random_state`
- метрики: `accuracy`, `f1_macro`
- артефакты: `model.pkl`, `confusion_matrix.png`, зарегистрированная sklearn-модель
