"""
data.py — модуль загрузки и разбиения исходных данных.
"""

import pandas as pd
import logging
from pathlib import Path
from typing import Tuple

logger = logging.getLogger(__name__)


def load_data(path: str, sample_size: int | None = None) -> pd.DataFrame:
    """
    Загружает данные из parquet-файла.

    Args:
        path (str): путь к parquet-файлу.
        sample_size (int | None): количество строк для подвыборки (опционально).

    Returns:
        pd.DataFrame: загруженные данные.
    """
    path = Path(path)
    logger.info(f"Загрузка данных из {path}...")
    df = pd.read_parquet(path)

    if sample_size and len(df) > sample_size:
        df = df.sample(sample_size, random_state=42)
        logger.info(f"Подвыборка: {sample_size} строк")

    logger.info(f"Размер данных: {df.shape}")
    return df


def split_features_labels(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Делит набор данных на признаки (X) и метки (y).

    Args:
        df (pd.DataFrame): полный датафрейм.
        target_col (str): имя колонки с целевой меткой.

    Returns:
        Tuple[pd.DataFrame, pd.Series]: кортеж (X, y)
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y