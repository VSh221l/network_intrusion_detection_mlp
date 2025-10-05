"""
preprocess.py — модуль предобработки данных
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
    Нормализует числовые признаки.
    Сохраняет обученный StandardScaler для последующего использования.
    """
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(X)
    
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(save_dir) / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    logger.info(f"StandardScaler сохранён в {save_dir}")
    return x_scaled


def encode_labels(y: pd.Series, save_dir: str = "models") -> np.ndarray:
    """
    Кодирует текстовые метки классов в числовые значения.
    Сохраняет LabelEncoder.
    """
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(save_dir) / "encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)

    logger.info(f"LabelEncoder сохранён в {save_dir}")
    return y_encoded


def balance_data(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Балансирует классы с помощью SMOTE (при необходимости).
    """
    smote = SMOTE(random_state=42)
    x_res, y_res = smote.fit_resample(X, y)
    logger.info("Данные сбалансированы методом SMOTE")
    return x_res, y_res
