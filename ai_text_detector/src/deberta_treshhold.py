import json
import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
)

# ============================================================
# PATHS — НАСТРОЙ САМ
# ============================================================

DATA_PATH = "data/semeval_task8_A.parquet"

# Путь именно к checkpoint-2500
CHECKPOINT_PATH = "results/deberta_checkpoints_20k/checkpoint-2500"

RESULTS_DIR = "results"

METRICS_PATH = os.path.join(
    RESULTS_DIR,
    "deberta_20k_threshold_analysis.json"
)

PREDICTIONS_PATH = os.path.join(
    RESULTS_DIR,
    "deberta_20k_predictions.npz"
)

# ============================================================
# SETTINGS
# ============================================================

MAX_LENGTH = 256
BATCH_SIZE = 4
SEED = 42

TRAIN_SIZE = 20000
DEV_SIZE = 5000
TEST_SIZE = 5000


# ============================================================
# SEED
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# STRATIFIED SAMPLE
# ТА ЖЕ ЛОГИКА, ЧТО И В TRAINING CODE
# ============================================================

def stratified_sample(df, size):
    if size >= len(df):
        return df.copy()

    parts = []

    for label, group in df.groupby("ai_label"):
        n = round(size * len(group) / len(df))

        part = group.sample(
            n=n,
            random_state=SEED
        )

        parts.append(part)

    result = pd.concat(parts)

    # Если получилось больше нужного количества
    if len(result) > size:
        result = result.sample(
            n=size,
            random_state=SEED
        )

    # Если получилось меньше
    elif len(result) < size:
        selected_ids = set(result["id"])

        remaining = df[
            ~df["id"].isin(selected_ids)
        ]

        extra = remaining.sample(
            n=size - len(result),
            random_state=SEED
        )

        result = pd.concat([result, extra])

    # Финальное перемешивание
    result = result.sample(
        frac=1.0,
        random_state=SEED
    ).reset_index(drop=True)

    return result


# ============================================================
# DATASET
# ============================================================

class TextDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=MAX_LENGTH,
        )

        encoding["labels"] = int(self.labels[idx])

        return encoding


# ============================================================
# INFERENCE
# ============================================================

def predict(model, dataset, tokenizer):
    device = torch.device("cpu")

    model.to(device)
    model.eval()

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        return_tensors="pt",
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    all_logits = []

    print(f"Running inference on {len(dataset)} samples...")

    with torch.no_grad():

        for step, batch in enumerate(loader):

            labels = batch.pop("labels")

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**batch)

            logits = outputs.logits

            all_logits.append(
                logits.cpu().numpy()
            )

            if (step + 1) % 100 == 0:
                print(
                    f"  {step + 1}/{len(loader)} batches"
                )

    return np.concatenate(all_logits, axis=0)


# ============================================================
# SOFTMAX
# ============================================================

def softmax(logits):
    logits = logits - np.max(
        logits,
        axis=1,
        keepdims=True
    )

    exp_logits = np.exp(logits)

    return exp_logits / np.sum(
        exp_logits,
        axis=1,
        keepdims=True
    )


# ============================================================
# METRICS FOR THRESHOLD
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):
    y_pred = (
            probabilities >= threshold
    ).astype(int)

    return {
        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "mcc": float(
            matthews_corrcoef(
                y_true,
                y_pred
            )
        ),
    }


# ============================================================
# THRESHOLD SEARCH
# ============================================================

def find_best_threshold(
        y_true,
        probabilities
):
    thresholds = np.arange(
        0.05,
        0.951,
        0.05
    )

    results = []

    for threshold in thresholds:
        metrics = calculate_metrics(
            y_true,
            probabilities,
            threshold
        )

        results.append(metrics)

    # Лучший threshold по F1
    best_f1 = max(
        results,
        key=lambda x: x["f1"]
    )

    # Лучший threshold по MCC
    best_mcc = max(
        results,
        key=lambda x: x["mcc"]
    )

    return results, best_f1, best_mcc


# ============================================================
# MAIN
# ============================================================

def main():
    set_seed(SEED)

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    print("=" * 60)
    print("DeBERTa threshold analysis")
    print("=" * 60)

    print()
    print("Device: CPU")
    print("Checkpoint:", CHECKPOINT_PATH)
    print()

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print("Loading dataset...")

    df = pd.read_parquet(DATA_PATH)

    print("Full dataset:", df.shape)

    # --------------------------------------------------------
    # RECREATE SAME SAMPLES
    # --------------------------------------------------------

    train_df = df[
        df["split"] == "train"
        ].copy()

    dev_df = df[
        df["split"] == "dev"
        ].copy()

    test_df = df[
        df["split"] == "test"
        ].copy()

    train_df = stratified_sample(
        train_df,
        TRAIN_SIZE
    )

    dev_df = stratified_sample(
        dev_df,
        DEV_SIZE
    )

    test_df = stratified_sample(
        test_df,
        TEST_SIZE
    )

    print()
    print("Selected datasets:")

    print(
        "Train:",
        len(train_df),
        "human =",
        int((train_df["ai_label"] == 0).sum()),
        "AI =",
        int((train_df["ai_label"] == 1).sum())
    )

    print(
        "Dev:",
        len(dev_df),
        "human =",
        int((dev_df["ai_label"] == 0).sum()),
        "AI =",
        int((dev_df["ai_label"] == 1).sum())
    )

    print(
        "Test:",
        len(test_df),
        "human =",
        int((test_df["ai_label"] == 0).sum()),
        "AI =",
        int((test_df["ai_label"] == 1).sum())
    )

    # --------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------

    print()
    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        CHECKPOINT_PATH
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print("Loading model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT_PATH
    )

    model.float()

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    dev_dataset = TextDataset(
        dev_df["text"].tolist(),
        dev_df["ai_label"].to_numpy(),
        tokenizer
    )

    test_dataset = TextDataset(
        test_df["text"].tolist(),
        test_df["ai_label"].to_numpy(),
        tokenizer
    )

    # --------------------------------------------------------
    # DEV INFERENCE
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("DEV INFERENCE")
    print("=" * 60)

    dev_logits = predict(
        model,
        dev_dataset,
        tokenizer
    )

    dev_probabilities = softmax(
        dev_logits
    )[:, 1]

    dev_labels = dev_df[
        "ai_label"
    ].to_numpy()

    # --------------------------------------------------------
    # TEST INFERENCE
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("TEST INFERENCE")
    print("=" * 60)

    test_logits = predict(
        model,
        test_dataset,
        tokenizer
    )

    test_probabilities = softmax(
        test_logits
    )[:, 1]

    test_labels = test_df[
        "ai_label"
    ].to_numpy()

    # --------------------------------------------------------
    # AUC
    # --------------------------------------------------------

    dev_auc = roc_auc_score(
        dev_labels,
        dev_probabilities
    )

    test_auc = roc_auc_score(
        test_labels,
        test_probabilities
    )

    print()
    print("=" * 60)
    print("ROC-AUC")
    print("=" * 60)

    print("Dev :", dev_auc)
    print("Test:", test_auc)

    # --------------------------------------------------------
    # THRESHOLD SEARCH
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("THRESHOLD SEARCH")
    print("=" * 60)

    dev_thresholds, best_f1, best_mcc = find_best_threshold(
        dev_labels,
        dev_probabilities
    )

    # --------------------------------------------------------
    # PRINT DEV TABLE
    # --------------------------------------------------------

    print()
    print(
        f"{'Threshold':>10} "
        f"{'Accuracy':>10} "
        f"{'Precision':>10} "
        f"{'Recall':>10} "
        f"{'F1':>10} "
        f"{'MCC':>10}"
    )

    print("-" * 65)

    for result in dev_thresholds:
        print(
            f"{result['threshold']:>10.2f} "
            f"{result['accuracy']:>10.4f} "
            f"{result['precision']:>10.4f} "
            f"{result['recall']:>10.4f} "
            f"{result['f1']:>10.4f} "
            f"{result['mcc']:>10.4f}"
        )

    # --------------------------------------------------------
    # BEST THRESHOLDS
    # --------------------------------------------------------

    print()
    print("Best threshold by F1:")
    print(best_f1)

    print()
    print("Best threshold by MCC:")
    print(best_mcc)

    # --------------------------------------------------------
    # APPLY BEST F1 THRESHOLD TO TEST
    # --------------------------------------------------------

    best_threshold = best_f1["threshold"]

    test_metrics = calculate_metrics(
        test_labels,
        test_probabilities,
        best_threshold
    )

    test_metrics["roc_auc"] = float(
        test_auc
    )

    # --------------------------------------------------------
    # TEST PREDICTION DISTRIBUTION
    # --------------------------------------------------------

    test_predictions = (
            test_probabilities >= best_threshold
    ).astype(int)

    test_pred_human = int(
        (test_predictions == 0).sum()
    )

    test_pred_ai = int(
        (test_predictions == 1).sum()
    )

    print()
    print("=" * 60)
    print("TEST WITH BEST DEV THRESHOLD")
    print("=" * 60)

    for key, value in test_metrics.items():
        print(
            f"{key}: {value}"
        )

    print()
    print("Predicted human:", test_pred_human)
    print("Predicted AI   :", test_pred_ai)

    # --------------------------------------------------------
    # SAVE RAW PREDICTIONS
    # --------------------------------------------------------

    print()
    print("Saving predictions...")

    np.savez(
        PREDICTIONS_PATH,

        dev_logits=dev_logits,
        test_logits=test_logits,

        dev_probabilities=dev_probabilities,
        test_probabilities=test_probabilities,

        dev_labels=dev_labels,
        test_labels=test_labels,
    )

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    output = {
        "checkpoint": CHECKPOINT_PATH,

        "seed": SEED,

        "max_length": MAX_LENGTH,

        "batch_size": BATCH_SIZE,

        "dev_size": len(dev_df),

        "test_size": len(test_df),

        "dev_auc": float(dev_auc),

        "test_auc": float(test_auc),

        "thresholds": dev_thresholds,

        "best_threshold_by_f1": best_f1,

        "best_threshold_by_mcc": best_mcc,

        "test_metrics_at_best_f1_threshold": test_metrics,

        "test_prediction_distribution": {
            "human": test_pred_human,
            "ai": test_pred_ai,
        },
    }

    with open(
            METRICS_PATH,
            "w",
            encoding="utf-8"
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False
        )

    print()
    print("=" * 60)
    print("DONE")
    print("=" * 60)

    print()
    print("Metrics saved to:")
    print(METRICS_PATH)

    print()
    print("Predictions saved to:")
    print(PREDICTIONS_PATH)


if __name__ == "__main__":
    main()
