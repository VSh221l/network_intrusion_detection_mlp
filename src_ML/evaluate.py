"""
evaluate.py — оценка и визуализация для моделей RandomForest / CatBoost.
"""
import logging
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score


logger = logging.getLogger(__name__)

def evaluate_model(model, X_test, y_test, models_dir="models", reports_dir="reports"):
    """
    Оценивает модель на тестовых данных, используя сохранённый LabelEncoder.
    Корректно работает даже если в тесте не встречаются все классы.
    """
    encoder_path = Path(models_dir) / "encoder.pkl"
    if not encoder_path.exists():
        raise FileNotFoundError(f"❌ Не найден LabelEncoder: {encoder_path}")

    with open(encoder_path, "rb") as f:
        encoder = pickle.load(f)
    classes = encoder.classes_

    logger.info("📊 Оценка модели...")
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")

    logger.info(f"✅ Accuracy={acc:.4f}, F1(macro)={f1_macro:.4f}")

    # Создаём отчёт, даже если не все классы есть в y_test
    report = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(classes)),
        target_names=classes,
        zero_division=0,
        output_dict=False
    )
    logger.info("\n" + report)

    # Сохраним confusion matrix (возможно, часть строк/столбцов будет пустой)
    cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(classes)))
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    Path(reports_dir).mkdir(exist_ok=True)
    plt.savefig(Path(reports_dir) / "confusion_matrix.png")
    plt.close()
    logger.info("💾 Confusion Matrix сохранена.")

    # Сохраним отчёт CSV
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(classes)),
        target_names=classes,
        zero_division=0,
        output_dict=True,
    )
    pd.DataFrame(report_dict).transpose().to_csv(Path(reports_dir) / "classification_report.csv")
    logger.info("💾 Classification report сохранён.")