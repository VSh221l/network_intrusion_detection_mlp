"""
prepare_data.py — сборка и предварительная проверка датасета CICIDS 2018.

Назначение:
    - Проверяет корректность parquet-файлов.
    - Загружает данные из каждого файла.
    - Делает подвыборку (по sample_per_file).
    - Объединяет всё в один DataFrame.
    - Сохраняет итоговый parquet в data/processed/.
    - Печатает базовую статистику и распределение классов.

Использование:
    python prepare_data.py
"""

import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm
import logging
from typing import List, Optional

# === Настройки логирования ===
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)


# === Проверка валидности parquet-файла ===
def is_valid_parquet(path: Path) -> bool:
    """
    Проверяет, что файл начинается и заканчивается сигнатурой 'PAR1'.

    Args:
        path (Path): путь к файлу

    Returns:
        bool: True, если файл корректный parquet.
    """
    try:
        with open(path, "rb") as f:
            head = f.read(4)
            f.seek(-8, 2)
            tail = f.read(8)
        return b"PAR1" in head and b"PAR1" in tail
    except Exception:
        return False


# === Основная функция объединения parquet-файлов ===
def merge_parquet_files(
    src_dir: str | Path,
    dst_path: str | Path,
    sample_per_file: Optional[int] = 100_000,
) -> pd.DataFrame:
    """
    Объединяет parquet-файлы из директории в единый датасет.

    Args:
        src_dir (str | Path): путь к папке с исходными parquet-файлами.
        dst_path (str | Path): путь для сохранения объединённого parquet.
        sample_per_file (int, optional): количество строк для подвыборки из каждого файла.

    Returns:
        pd.DataFrame: объединённый датафрейм.
    """
    src_dir, dst_path = Path(src_dir), Path(dst_path)
    src_dir.mkdir(parents=True, exist_ok=True)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    parquet_files: List[Path] = sorted(src_dir.glob("*.parquet"))
    logger.info(f"🔍 Найдено parquet-файлов: {len(parquet_files)}")

    dfs: List[pd.DataFrame] = []

    for f in tqdm(parquet_files, desc="📂 Обработка файлов"):
        try:
            # Проверка валидности
            if not is_valid_parquet(f):
                logger.warning(f"⚠️ Пропуск: {f.name} — невалидный parquet-файл.")
                continue

            # Загрузка файла
            pq_file = pq.ParquetFile(f)
            cols = pq_file.schema.names
            df_part = pd.read_parquet(f, columns=cols, engine="pyarrow")

            # Подвыборка (если файл слишком большой)
            if sample_per_file and len(df_part) > sample_per_file:
                df_part = df_part.sample(sample_per_file, random_state=42)

            dfs.append(df_part)
            logger.info(f"✅ {f.name}: {len(df_part)} строк, {len(cols)} колонок")

        except Exception as e:
            logger.error(f"❌ Ошибка при чтении {f.name}: {e}")

    if not dfs:
        raise RuntimeError("🚫 Не найдено валидных parquet-файлов.")

    # === Объединение всех частей ===
    df_full = pd.concat(dfs, ignore_index=True)
    df_full.to_parquet(dst_path, index=False)
    logger.info(f"📦 Итоговый датасет сохранён в: {dst_path}")
    logger.info(f"📊 Размер итогового DataFrame: {df_full.shape}")

    # === Мини-EDA (краткий отчёт) ===
    _print_data_summary(df_full)

    return df_full


# === Мини-EDA: быстрая статистика ===
def _print_data_summary(df: pd.DataFrame) -> None:
    """
    Выводит базовую информацию о собранном датасете:
    - количество строк и столбцов,
    - наличие пропусков,
    - распределение классов (если есть Label).
    """
    logger.info("📈 --- Краткий отчёт по данным ---")
    logger.info(f"🔹 Число строк: {len(df):,}")
    logger.info(f"🔹 Число признаков: {len(df.columns)}")

    # Пропущенные значения
    missing = df.isnull().sum().sum()
    if missing > 0:
        logger.warning(f"⚠️ Найдено {missing:,} пропущенных значений.")
    else:
        logger.info("✅ Пропущенные значения отсутствуют.")

    # Распределение меток
    if "Label" in df.columns:
        label_dist = df["Label"].value_counts(normalize=True).head(15)
        logger.info("📊 Топ-15 классов по частоте:")
        for label, freq in label_dist.items():
            logger.info(f"   {label:<40s} {freq:.3%}")
    else:
        logger.warning("⚠️ Колонка 'Label' не найдена — пропуск распределения.")


# === Точка входа ===
if __name__ == "__main__":
    merged_df = merge_parquet_files(
        src_dir="data/raw",
        dst_path="data/processed/merged_dataset.parquet",
        sample_per_file=100_000,
    )