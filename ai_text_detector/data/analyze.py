import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix
)

# ============================================================
# НАСТРОЙКИ
# ============================================================

CSV_PATH = r"C:\code\DW\ai_text_detector\data\seed42_test_probs.csv"

START_THRESHOLD = 0.50
END_THRESHOLD = 0.99
STEP = 0.01

# Подробный анализ конкретного порога
DETAILED_THRESHOLD = 0.99

# ============================================================
# ЗАГРУЗКА
# ============================================================

df = pd.read_csv(CSV_PATH)

y_true = df["label"].values
prob_ai = df["prob_ai"].values

# ============================================================
# АНАЛИЗ ПОРОГОВ
# ============================================================

thresholds = np.arange(
    START_THRESHOLD,
    END_THRESHOLD + STEP / 2,
    STEP
)

print(f"File: {CSV_PATH}")
print(f"Samples: {len(df)}")
print()

print(
    f"{'Threshold':>10} "
    f"{'Human':>8} "
    f"{'AI':>8} "
    f"{'AI %':>8} "
    f"{'Accuracy':>10} "
    f"{'Precision':>10} "
    f"{'Recall':>10} "
    f"{'F1':>10} "
    f"{'MCC':>10}"
)

print("-" * 100)

for threshold in thresholds:
    y_pred = (prob_ai >= threshold).astype(int)

    human_count = np.sum(y_pred == 0)
    ai_count = np.sum(y_pred == 1)
    ai_percent = ai_count / len(y_pred) * 100

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)

    print(
        f"{threshold:10.3f} "
        f"{human_count:8d} "
        f"{ai_count:8d} "
        f"{ai_percent:7.2f}% "
        f"{accuracy:10.4f} "
        f"{precision:10.4f} "
        f"{recall:10.4f} "
        f"{f1:10.4f} "
        f"{mcc:10.4f}"
    )

# ============================================================
# ПОДРОБНЫЙ АНАЛИЗ КОНКРЕТНОГО ПОРОГА
# ============================================================

threshold = DETAILED_THRESHOLD

y_pred = (prob_ai >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
).ravel()

print()
print("=" * 60)
print(f"DETAILED ANALYSIS: threshold = {threshold:.2f}")
print("=" * 60)

print(f"Human predictions : {tn + fn}")
print(f"AI predictions    : {fp + tp}")
print()
print(f"TN (Human → Human): {tn}")
print(f"FP (Human → AI)   : {fp}")
print(f"FN (AI → Human)   : {fn}")
print(f"TP (AI → AI)      : {tp}")
print()

print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.4f}")
print(f"F1       : {f1_score(y_true, y_pred, zero_division=0):.4f}")
print(f"MCC      : {matthews_corrcoef(y_true, y_pred):.4f}")
print(f"FPR      : {fp / (fp + tn):.4f}")
print(f"FNR      : {fn / (fn + tp):.4f}")
