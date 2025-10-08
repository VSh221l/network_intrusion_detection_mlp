"""
model.py — создание, обучение и сохранение MLPClassifier.
"""

from sklearn.neural_network import MLPClassifier
import pickle
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def create_model() -> MLPClassifier:
    """
    Создаёт модель MLPClassifier с параметрами по умолчанию.

    Returns:
        MLPClassifier: не обученная модель.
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
        verbose=False,
    )
    return model


def train_model(model: MLPClassifier, X_train, y_train) -> MLPClassifier:
    """
    Обучает модель на данных.

    Args:
        model (MLPClassifier): модель для обучения.
        X_train (np.ndarray): матрица признаков.
        y_train (np.ndarray): вектор меток.

    Returns:
        MLPClassifier: обученная модель.
    """
    logger.info("Начало обучения модели...")
    model.fit(X_train, y_train)
    logger.info("Обучение завершено.")
    return model


def save_model(model: Any, save_path: str = "models/mlp_model.pkl") -> None:
    """
    Сохраняет модель на диск.

    Args:
        model (Any): обученная модель.
        save_path (str): путь для сохранения файла.
    """
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "wb") as f:
        pickle.dump(model, f)

    logger.info(f"Модель сохранена в {path}")
