"""
prepare_data.py — объединяет загрузку, маппинг, балансировку и деление на train/test.
Поддерживает два режима:
  • balance=True  → равномерное распределение по классам (для чистоты обучения);
  • balance=False → реальное распределение классов (для оценки в реальных условиях).
"""

import logging
from pathlib import Path
import random
import pandas as pd
import pyarrow.parquet as pq
from src_ML.data import load_data
from scripts.mapping import map_attack_family
from src_ML.preprocess import encode_labels, encode_labels_with_encoder

logger = logging.getLogger(__name__)


def load_and_prepare_dataset(
    train_parquet_path: str = "data/raw",
    test_parquet_path: str = "data/test",
    sample_per_class: int = 12000,
    balance: bool = True,
    num_test_files: int = 10,
):
    """
    Вычисляет Family из Label и собирает тренировочную выборку из всех parquet-файлов с равномерным
    количеством строк по каждому классу Family (по sample_per_class строк на класс),
    и тестовую выборку из одного случайно выбранного файла (или нескольких).
    """

    folder = Path(train_parquet_path)
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"❌ Нет файлов в {folder.resolve()}")

    # === Выбор test-файлов ===
    train_files = [f for f in files]
    logger.info(f"🎓 Тренировочные файлы: {[f.name for f in train_files]}")

    # === Сборка TRAIN ===
    dfs = []
    if balance:
        target_classes = [
            "Normal", "DoS", "DDoS", "DDoS/DoS",
            "Botnet", "BruteForce", "Web", "Infiltration"
        ]
        counters = {cls: 0 for cls in target_classes}
        total_target = sample_per_class * len(target_classes)
        logger.info(f"⚖️ Балансировка: {sample_per_class}×{len(target_classes)} ≈ {total_target:,} строк")

        for f in files:
            try:
                # читаем и проверяем структуру
                logger.info(f"📄 Обрабатываем {f.name}")
                meta = pq.ParquetFile(f)
                cols = meta.schema.names
                part = load_data(str(f))

                # создаём Family
                part["Family"] = part["Label"].apply(map_attack_family)

                # подбираем недостающие строки
                for fam in counters.keys():
                    need = sample_per_class - counters[fam]
                    if need <= 0:
                        continue

                    subset = part[part["Family"] == fam]
                    if subset.empty:
                        continue

                    take = min(need, len(subset))
                    sample = subset.sample(take, random_state=42)
                    dfs.append(sample)
                    counters[fam] += take

                # выходим, если все собрали
                if all(v >= sample_per_class for v in counters.values()):
                    break

            except Exception as e:
                logger.warning(f"⚠️ Ошибка при обработке {f.name}: {e}")

        if not dfs:
            raise ValueError("❌ Балансировка не удалась — нет подходящих классов.")
        train_df = pd.concat(dfs, ignore_index=True)
    else:
        dfs = []
        for f in train_files:
            part = load_data(str(f), sample_size=sample_per_class)
            logger.info(part["Label"].value_counts())
            part["Family"] = part["Label"].apply(map_attack_family)
            dfs.append(part)
        train_df = pd.concat(dfs, ignore_index=True)
        logger.info(f"✅ Без балансировки. Объём: {len(train_df):,}")

    # === Сборка TEST ===
    test_sample_per_class = int(sample_per_class*0.2)

    folder = Path(test_parquet_path)
    test_files = sorted(folder.glob("*.parquet"))

    test_parts = []
    if not files:
        raise FileNotFoundError(f"❌ Нет файлов в {folder.resolve()}")
    for f in test_files:
        df = load_data(str(f), sample_size=test_sample_per_class) # равномерно заполняем тестовую выборку из каждого файла
        logger.info(df["Label"].value_counts())
        df["Family"] = df["Label"].apply(map_attack_family)
        test_parts.append(df)
    test_df = pd.concat(test_parts, ignore_index=True)

    # === Разделение на признаки и метки ===
    if "Family" not in df.columns:
        raise KeyError("❌ Колонка 'Family' не найдена в данных после маппинга.")

    # === Train/Test Split ===
    X_train = train_df.drop(columns=["Family", "Label"], errors="ignore")
    y_train = encode_labels(train_df, target_col="Family")

    y_test, test_df = encode_labels_with_encoder(test_df, target_col="Family")
    X_test = test_df.drop(columns=["Family", "Label"], errors="ignore")



    # X_train, X_test, y_train, y_test = train_test_split(
    #     X, y, test_size=0.25, random_state=42, stratify=y
    # )


    logger.info(f"✅ Train: {X_train.shape}, Test: {X_test.shape}")
    logger.info(f"📈 Распределение train:\n{pd.Series(y_train).value_counts()}")
    logger.info(f"📈 Распределение test:\n{pd.Series(y_test).value_counts()}")

    return X_train, X_test, y_train, y_test
