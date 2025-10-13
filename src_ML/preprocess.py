"""
preprocess.py — предобработка для классических ML-моделей (RandomForest, CatBoost).
CatBoost не требует стандартизации, но выигрывает от логарифмирования признаков
с экстремальным диапазоном значений.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler
import pickle
import logging
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)

# ==============================================================
# Кодирование меток
# ==============================================================

def encode_labels(df: pd.DataFrame, target_col: str = "Family", save_dir="models") -> np.ndarray:
    """
    Кодирует метки (в train) и сохраняет LabelEncoder.
    Возвращает вектор y того же размера, что и df.
    """
    if target_col not in df.columns:
        raise KeyError(f"target_col '{target_col}' не найден в df.columns")

    encoder = LabelEncoder()
    y = encoder.fit_transform(df[target_col].astype(str))

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(save_dir) / "encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)
    logger.info(f"✅ LabelEncoder сохранён ({len(encoder.classes_)} классов)")
    return y


def encode_labels_with_encoder(
    df: pd.DataFrame,
    target_col: str = "Family",
    models_dir: str = "models"
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Кодирует метки с использованием ранее сохранённого LabelEncoder.
    Удаляет неизвестные классы и возвращает y_encoded и обновлённый df.
    """
    encoder_path = Path(models_dir) / "encoder.pkl"
    if not encoder_path.exists():
        raise FileNotFoundError(f"❌ LabelEncoder не найден по пути: {encoder_path}")

    with open(encoder_path, "rb") as f:
        encoder: LabelEncoder = pickle.load(f)

    if target_col not in df.columns:
        raise KeyError(f"target_col '{target_col}' не найден в df.columns")

    known = set(encoder.classes_)
    values = df[target_col].astype(str)
    mask_known = values.isin(known)
    unknown_values = sorted(set(values[~mask_known].unique()))

    if len(unknown_values) > 0:
        logger.warning(f"⚠️ Обнаружены неизвестные классы (будут удалены): {unknown_values}")
        df = df.loc[mask_known].reset_index(drop=True)

    y_encoded = encoder.transform(df[target_col].astype(str))
    logger.info(f"✅ Кодирование завершено. Используем {len(encoder.classes_)} классов.")
    return y_encoded, df


# ==============================================================
# Вспомогательные функции
# ==============================================================

def _to_numeric_safe(s: pd.Series) -> pd.Series:
    """Безопасное приведение к числовому типу (неконвертируемые → NaN)."""
    return pd.to_numeric(s, errors="coerce")


def safe_div(a, b, eps=1e-6):
    """Безопасное деление: a / (b + eps)."""
    return a / (b + eps)


def safe_log(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """
    Применяет log1p к heavy-tailed колонкам с безопасной коррекцией:
    - если есть отрицательные значения — добавляет сдвиг;
    - пропускает отсутствующие колонки;
    - заполняет NaN медианой.
    """
    df = df.copy()
    for c in cols:
        if c not in df.columns:
            continue
        df[c] = _to_numeric_safe(df[c])
        col_min = df[c].min(skipna=True)
        shift = -col_min if col_min < 0 else 0.0
        try:
            df[c] = np.log1p(df[c] + shift)
        except Exception as e:
            logger.warning(f"⚠️ Не удалось логарифмировать {c}: {e}")
            df[c] = df[c].fillna(0.0)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.median(numeric_only=True), inplace=True)
    return df


# ==============================================================
# Feature Engineering
# ==============================================================

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Добавляет derived-признаки, отражающие интенсивность, баланс и ритмику потока.
    """
    df = df.copy()
    has = df.__contains__

    # === 1. Интенсивность и баланс потока ===
    if has("Total Fwd Packets") and has("Total Backward Packets"):
        df["Traffic_Balance"] = safe_div(
            df["Total Fwd Packets"] - df["Total Backward Packets"],
            df["Total Fwd Packets"] + df["Total Backward Packets"] + 1.0
        )

    if has("Flow IAT Std") and has("Flow IAT Mean"):
        df["Flow_Stability"] = safe_div(df["Flow IAT Std"], df["Flow IAT Mean"] + 1.0)

    if has("Bwd Packets/s") and has("Fwd Packets/s"):
        df["Response_Ratio"] = safe_div(df["Bwd Packets/s"] + 1.0, df["Fwd Packets/s"] + 1.0)

    if has("Flow Bytes/s") and has("Flow Duration"):
        df["Throughput_Efficiency"] = safe_div(df["Flow Bytes/s"], df["Flow Duration"] + 1.0)

    # === 2. DDoS-чувствительные признаки ===
    if has("Flow Packets/s") and has("Flow Bytes/s"):
        df["Flow_Pulse"] = safe_div((df["Flow Packets/s"] ** 2), df["Flow Bytes/s"] + 1.0)

    if has("Fwd Packets/s") and has("Bwd Packets/s"):
        df["Burst_Symmetry"] = safe_div(
            np.abs(df["Fwd Packets/s"] - df["Bwd Packets/s"]),
            df["Fwd Packets/s"] + df["Bwd Packets/s"] + 1.0
        )

    # === 3. Временные и объёмные соотношения ===
    if has("Total Fwd Packets") and has("Flow Duration"):
        df["Packets_per_Duration"] = safe_div(df["Total Fwd Packets"], df["Flow Duration"] + 1.0)

    if has("Total Length of Fwd Packets") and has("Flow Duration"):
        df["Bytes_per_Duration"] = safe_div(df["Total Length of Fwd Packets"], df["Flow Duration"] + 1.0)

    if has("Fwd IAT Mean") and has("Bwd IAT Mean"):
        df["IAT_Ratio"] = safe_div(df["Fwd IAT Mean"] + 1.0, df["Bwd IAT Mean"] + 1.0)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.median(numeric_only=True), inplace=True)
    return df


# ==============================================================
# Масштабирование
# ==============================================================

def normilize_data(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    scaler_type="robust",
    save_dir="models"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Масштабирование данных + добавление derived и логарифмированных признаков.
    """
    numeric_cols = X_train.select_dtypes(include=["number"]).columns
    X_train = X_train[numeric_cols].fillna(X_train.median(numeric_only=True))
    X_test = X_test[numeric_cols].fillna(X_train.median(numeric_only=True))

    # Добавляем новые фичи
    X_train = add_time_features(X_train)
    X_test = add_time_features(X_test)

    # Scaler по желанию (для RF не обязателен, для MLP полезен)
    scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(save_dir) / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    logger.info(f"💾 Scaler ({scaler_type}) сохранён. Размеры: train={X_train.shape}, test={X_test.shape}")
    return X_train_scaled, X_test_scaled