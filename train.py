"""
train.py — обучение RandomForest / CatBoost на IDS-датасете.
"""
from catboost import CatBoostClassifier
import logging
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from src_ML.preprocess import normilize_data
from scripts.prepare_data import load_and_prepare_dataset
from scripts.split_files import split_parquet_dataset
from src_ML.evaluate import evaluate_model


logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

def main():
    logger.info("🚀 Запуск обучения классической ML-модели")

    X_train, X_test, y_train, y_test = load_and_prepare_dataset(
        train_parquet_path="data/train",
        sample_per_class=50000,
        balance=False
    )

    X_train_scaled, X_test_scaled = normilize_data(X_train, X_test)

    use_catboost = False
    if use_catboost:
        logger.info("🌿 Обучение CatBoostClassifier")
        model = CatBoostClassifier(
            iterations=300,
            depth=8,
            learning_rate=0.1,
            loss_function="MultiClass",
            eval_metric="Accuracy",
            task_type="CPU",
            verbose=50,
            auto_class_weights='Balanced'
        )
        model.fit(X_train_scaled, y_train)
    else:
        logger.info("🌲 Обучение RandomForestClassifier")
        model = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            max_depth=50,
            n_jobs=-1,
            random_state=42,
            verbose=1
        )
        model.fit(X_train_scaled, y_train)

    Path("models").mkdir(exist_ok=True)
    with open("models/ml_model.pkl", "wb") as f:
        pickle.dump(model, f)
    logger.info("💾 Модель сохранена в models/ml_model.pkl")

    evaluate_model(model, X_test_scaled, y_test)

    # Проверим уникальные Flow ID (если есть)
    if "Flow ID" in X_train.columns:
        overlap_flows = set(X_train["Flow ID"]).intersection(set(X_test["Flow ID"]))
        print(f"🔍 Пересечение Flow ID между train и test: {len(overlap_flows)}")

if __name__ == "__main__":
    split_parquet_dataset(
        input_dir="data/raw",
        train_dir="data/train",
        test_dir="data/test",
        test_size=0.2,
        random_state=37
    )
    main()