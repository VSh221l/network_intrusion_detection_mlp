"""
data.py — модуль загрузки и разбиения исходных данных.
"""
import pandas as pd
import logging
from pathlib import Path
from typing import Tuple

logger = logging.getLogger(__name__)

def load_data(path: str, sample_size: int | None = None) -> pd.DataFrame:
    path = Path(path)
    logger.info(f"Загрузка данных из {path}...")
    df = pd.read_parquet(path)

    if sample_size and len(df) > sample_size:
        df = df.sample(sample_size, random_state=42)
        logger.info(f"Подвыборка: {sample_size} строк")

    logger.info(f"Размер данных: {df.shape}")
    return df

def split_features_labels(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y