"""
split_files.py — модуль для разбиения parquet-файлов на обучающую и тестовую части.
"""

import os
import logging
import numpy as np
from pathlib import Path
from typing import Union
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")


def split_parquet_dataset(
    input_dir: Union[str, Path],
    train_dir: Union[str, Path],
    test_dir: Union[str, Path],
    test_size: float = 0.2,
    random_state: int = 42,
    suffix_train: str = "_train",
    suffix_test: str = "_test"
) -> None:
    """
    Делит все Parquet-файлы в указанной директории на обучающую и тестовую части
    и сохраняет их в отдельные папки.

    Параметры
    ----------
    input_dir : str | Path
        Папка с исходными Parquet-файлами.
    train_dir : str | Path
        Папка, куда будут сохранены обучающие части.
    test_dir : str | Path
        Папка, куда будут сохранены тестовые части.
    test_size : float, optional
        Доля данных, которая попадёт в тестовую выборку (по умолчанию 0.2).
    random_state : int, optional
        Сид генератора случайных чисел для воспроизводимости (по умолчанию 42).
    suffix_train : str, optional
        Суффикс, добавляемый к имени обучающего файла (по умолчанию "_train").
    suffix_test : str, optional
        Суффикс, добавляемый к имени тестового файла (по умолчанию "_test").

    Примечания
    ----------
    • Каждый файл обрабатывается независимо от других.
    • Папки для train/test создаются автоматически, если их нет.
    • Имена файлов сохраняются, добавляются только суффиксы.
    """

    input_dir = Path(input_dir)
    train_dir = Path(train_dir)
    test_dir = Path(test_dir)
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted(input_dir.glob("*.parquet"))
    if not parquet_files:
        logger.warning(f"⚠️ В директории {input_dir.resolve()} не найдено .parquet-файлов.")
        return

    logger.info(f"📂 Найдено {len(parquet_files)} parquet-файлов в {input_dir}")

    for file_path in parquet_files:
        try:
            logger.info(f"🔍 Чтение файла: {file_path.name}...")
            df = pd.read_parquet(file_path)

            if df.empty:
                logger.warning(f"⚠️ Файл {file_path.name} пуст. Пропускаем.")
                continue

            # Делим строки внутри файла
            train_df, test_df = train_test_split(
                df, test_size=test_size, random_state=random_state, shuffle=True
            )

            base_name = file_path.stem
            train_out = train_dir / f"{base_name}{suffix_train}.parquet"
            test_out = test_dir / f"{base_name}{suffix_test}.parquet"

            # Сохраняем части
            train_df.to_parquet(train_out, index=False)
            test_df.to_parquet(test_out, index=False)

            logger.info(
                f"✅ Разделён {file_path.name}: "
                f"train={len(train_df)} строк → {train_out.name}, "
                f"test={len(test_df)} строк → {test_out.name}"
            )

        except Exception as exc:
            logger.error(f"💥 Ошибка при обработке {file_path.name}: {exc}", exc_info=True)

    logger.info(f"🏁 Разделение завершено. Train-файлы → '{train_dir}', Test-файлы → '{test_dir}'.")


def split_parquet_by_labels(
    input_dir: Union[str, Path],
    train_dir: Union[str, Path],
    test_dir: Union[str, Path],
    test_size: float = 0.2,
    random_state: int = 42,
    suffix_train: str = "_train",
    suffix_test: str = "_test"
) -> None:
    """
    Делит parquet-файлы по подтипам атак (по значениям столбца Label), а не по строкам.
    Это помогает тестировать способность модели обобщать на невиданные типы атак.

    Пример:
    ─ DDoS-HOIC идёт в test
    ─ DDoS-LOIC-UDP и DDoS-LOIC-HTTP идут в train

    Параметры
    ----------
    input_dir : str | Path
        Папка с исходными parquet-файлами.
    train_dir : str | Path
        Папка для train-файлов.
    test_dir : str | Path
        Папка для test-файлов.
    test_size : float
        Доля подтипов атак, которые попадут в тестовую часть.
    random_state : int
        Сид генератора случайных чисел.
    suffix_train : str
        Суффикс для train-файлов.
    suffix_test : str
        Суффикс для test-файлов.
    """

    input_dir = Path(input_dir)
    train_dir = Path(train_dir)
    test_dir = Path(test_dir)
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted(input_dir.glob("*.parquet"))
    if not parquet_files:
        logger.warning(f"⚠️ В директории {input_dir} нет .parquet-файлов.")
        return

    rng = np.random.default_rng(random_state)
    logger.info(f"📦 Найдено {len(parquet_files)} файлов для разбиения по подтипам атак.")

    for file_path in parquet_files:
        try:
            logger.info(f"🔍 Обработка файла: {file_path.name}")
            df = pd.read_parquet(file_path)

            if "Label" not in df.columns:
                logger.warning(f"⚠️ В {file_path.name} отсутствует колонка 'Label'. Пропуск.")
                continue

            unique_labels = sorted(df["Label"].unique())
            benign_labels = [lbl for lbl in unique_labels if "Benign" in lbl]
            attack_labels = [lbl for lbl in unique_labels if "Benign" not in lbl]

            if not attack_labels:
                logger.info(f"ℹ️ {file_path.name} содержит только Benign-трафик.")
                continue

            # Разделяем подтипы атак
            rng.shuffle(attack_labels)
            n_test = max(1, int(len(attack_labels) * test_size))
            test_subtypes = set(attack_labels[:n_test])
            train_subtypes = set(attack_labels[n_test:])

            logger.info(f"🧩 Подтипы train: {train_subtypes} | test: {test_subtypes}")

            # Создаём подмножества
            train_df = df[df["Label"].isin(train_subtypes | set(benign_labels))]
            test_df = df[df["Label"].isin(test_subtypes | set(benign_labels))]

            base_name = file_path.stem
            train_out = train_dir / f"{base_name}{suffix_train}.parquet"
            test_out = test_dir / f"{base_name}{suffix_test}.parquet"

            train_df.to_parquet(train_out, index=False)
            test_df.to_parquet(test_out, index=False)

            logger.info(
                f"✅ {file_path.name} → train={len(train_df)} строк, "
                f"test={len(test_df)} строк ({len(attack_labels)} атаковых подтипов)"
            )

        except Exception as exc:
            logger.error(f"💥 Ошибка при обработке {file_path.name}: {exc}", exc_info=True)

    logger.info(f"🏁 Разделение по подтипам завершено. Train → '{train_dir}', Test → '{test_dir}'.")

if __name__ == "__main__":
      split_parquet_dataset(
        input_dir="data/raw",
        train_dir="data/train",
        test_dir="data/test",
        test_size=0.2,
        random_state=37
    )
    # split_parquet_by_labels(
    #     input_dir="data/raw",
    #     train_dir="data/train",
    #     test_dir="data/test",
    #     test_size=0.2,
    #     random_state=37
    # )
