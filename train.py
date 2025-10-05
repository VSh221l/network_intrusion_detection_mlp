#!/usr/bin/env python3
"""
train.py — основной скрипт для обучения модели IDS-MLP
"""

import argparse
import logging
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
import pickle

from ids_mlp.data import load_data, split_features_labels
from ids_mlp.preprocess import preprocess_features, encode_labels, balance_data
from ids_mlp.model import create_model, train_model, save_model
from ids_mlp.evaluate import evaluate_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

def main(args):
    # === Загрузка данных ===
    df = load_data(args.data_path, sample_size=args.sample_size)
    X, y = split_features_labels(df, args.target_col)

    # === Предобработка ===
    X_scaled = preprocess_features(X)
    y_encoded = encode_labels(y)

    # === Балансировка ===
    if args.balance:
        X_scaled, y_encoded = balance_data(X_scaled, y_encoded)

    # === Разделение ===
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # === Создание и обучение модели ===
    model = create_model()
    model = train_model(model, X_train, y_train)
    save_model(model)

    # === Загрузка LabelEncoder для отчётов ===
    with open("models/encoder.pkl", "rb") as f:
        encoder = pickle.load(f)

    # === Оценка ===
    acc, report = evaluate_model(model, X_test, y_test, label_encoder=encoder)

    logging.info(f"✅ Финальная точность модели: {acc:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train IDS-MLP model")
    parser.add_argument("--data_path", type=str, required=True, help="Путь к parquet-файлу")
    parser.add_argument("--target_col", type=str, default="label", help="Имя колонки метки")
    parser.add_argument("--sample_size", type=int, default=100000, help="Размер подвыборки")
    parser.add_argument("--balance", action="store_true", help="Применять ли балансировку классов")
    args = parser.parse_args()

    main(args)
