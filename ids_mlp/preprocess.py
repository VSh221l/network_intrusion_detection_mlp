"""
preprocess.py — модуль предобработки данных.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import pickle
import logging
from pathlib import Path
from typing import Tuple

logger = logging.getLogger(__name__)


def preprocess_features(X: pd.DataFrame, save_dir: str = "models") -> np.ndarray:
    """
    Нормализует числовые признаки и сохраняет обученный StandardScaler.

    Args:
        X (pd.DataFrame): таблица признаков.
        save_dir (str): путь для сохранения scaler.pkl.

    Returns:
        np.ndarray: нормализованный массив признаков.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    save_path = Path(save_dir) / "scaler.pkl"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(scaler, f)

    logger.info(f"StandardScaler сохранён в {save_path}")
    return X_scaled


def encode_labels(y: pd.Series, save_dir: str = "models") -> np.ndarray:
    """
    Кодирует категориальные метки в числовые.

    Args:
        y (pd.Series): вектор меток классов.
        save_dir (str): путь для сохранения encoder.pkl.

    Returns:
        np.ndarray: закодированные метки.
    """
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    save_path = Path(save_dir) / "encoder.pkl"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(encoder, f)

    logger.info(f"LabelEncoder сохранён в {save_path}")
    return y_encoded


def balance_data(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Применяет oversampling методом SMOTE для балансировки классов.

    Args:
        X (np.ndarray): признаки.
        y (np.ndarray): метки.

    Returns:
        Tuple[np.ndarray, np.ndarray]: сбалансированные признаки и метки.
    """
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    logger.info("Данные сбалансированы методом SMOTE.")
    return X_res, y_res