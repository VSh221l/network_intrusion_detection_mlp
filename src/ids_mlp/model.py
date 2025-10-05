"""
model.py — модуль обучения и сохранения модели
"""

from sklearn.neural_network import MLPClassifier
import pickle
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

def create_model() -> MLPClassifier:
    """
    Создаёт и возвращает базовую модель MLPClassifier.
    """
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=128,
        learning_rate_init=0.001,
        max_iter=100,
        early_stopping=True,
        random_state=42,
        verbose=True
    )
    return model


def train_model(model: MLPClassifier, X_train, y_train) -> MLPClassifier:
    """
    Обучает модель на данных.
    """
    logger.info("Начало обучения модели MLPClassifier...")
    model.fit(X_train, y_train)
    logger.info("Обучение завершено.")
    return model


def save_model(model: Any, save_path: str = "models/mlp_model.pkl"):
    """
    Сохраняет обученную модель.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Модель сохранена в {save_path}")
