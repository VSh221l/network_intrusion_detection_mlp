"""
evaluate.py — модуль оценки и визуализации качества модели
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import numpy as np
import logging
from pathlib import Path


logger = logging.getLogger(__name__)

def evaluate_model(model, X_test, y_test, label_encoder=None, save_dir="reports"):
    """
    Рассчитывает метрики точности, строит confusion matrix и сохраняет отчёты.
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    logger.info("Оценка модели на тестовых данных...")

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    logger.info(f"Точность модели: {acc:.4f}")

    # Подробный отчёт по классам
    report = classification_report(y_test, y_pred, output_dict=True)
    report_text = classification_report(y_test, y_pred)
    with open(Path(save_dir) / "classification_report.txt", "w") as f:
        f.write(report_text)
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

    # График снижения функции потерь
    if hasattr(model, "loss_curve_"):
        plt.figure()
        plt.plot(model.loss_curve_)
        plt.title("Loss Curve")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.grid(True)
        plt.savefig(Path(save_dir) / "loss_curve.png")
        plt.close()

    logger.info("Confusion matrix и loss curve сохранены.")
    return acc, report
