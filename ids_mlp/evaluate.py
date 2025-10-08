"""
evaluate.py — оценка качества и визуализация результатов MLP-модели.
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import logging
from pathlib import Path
from typing import Any, Tuple

logger = logging.getLogger(__name__)


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_encoder: Any = None,
    save_dir: str = "reports",
) -> Tuple[float, dict]:
    """
    Оценивает модель и сохраняет метрики, confusion matrix и loss curve.

    Args:
        model (Any): обученная модель.
        X_test (np.ndarray): тестовые признаки.
        y_test (np.ndarray): тестовые метки.
        label_encoder (Any): LabelEncoder для расшифровки меток.
        save_dir (str): папка для сохранения отчётов и графиков.

    Returns:
        Tuple[float, dict]: точность модели и подробный отчёт по классам.
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    logger.info("Оценка модели...")

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    logger.info(f"Точность модели: {acc:.4f}")

    report_dict = classification_report(y_test, y_pred, output_dict=True)
    report_text = classification_report(y_test, y_pred)

    # Сохраняем текстовый отчёт
    (Path(save_dir) / "classification_report.txt").write_text(report_text)
    logger.info("Отчёт сохранён в reports/classification_report.txt")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

    if label_encoder:
        labels = label_encoder.classes_
        plt.xticks(np.arange(len(labels)) + 0.5, labels, rotation=45, ha="right")
        plt.yticks(np.arange(len(labels)) + 0.5, labels, rotation=0)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(Path(save_dir) / "confusion_matrix.png")
    plt.close()

    # График функции потерь
    if hasattr(model, "loss_curve_"):
        plt.figure()
        plt.plot(model.loss_curve_)
        plt.title("Loss Curve")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.grid(True)
        plt.savefig(Path(save_dir) / "loss_curve.png")
        plt.close()

    logger.info("Метрики и графики успешно сохранены.")
    return acc, report_dict
