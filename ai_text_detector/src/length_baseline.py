import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
)

DATA_PATH = "data/semeval_task8_A.parquet"
RESULTS_PATH = "results/length_baseline.py.json"


def evaluate(model, x, y):
    predictions = model.predict(x)
    probabilities = model.predict_proba(x)[:, 1]

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions),
        "recall": recall_score(y, predictions),
        "f1": f1_score(y, predictions),
        "roc_auc": roc_auc_score(y, probabilities),
        "mcc": matthews_corrcoef(y, predictions),
    }


def main():
    df = pd.read_parquet(DATA_PATH)

    train = df[df["split"] == "train"]
    dev = df[df["split"] == "dev"]
    test = df[df["split"] == "test"]

    x_train = train["text"].astype(str).str.len().to_numpy().reshape(-1, 1)
    y_train = train["ai_label"].to_numpy().ravel()

    x_dev = dev["text"].astype(str).str.len().to_numpy().reshape(-1, 1)
    y_dev = dev["ai_label"].to_numpy().ravel()

    x_test = test["text"].astype(str).str.len().to_numpy().reshape(-1, 1)
    y_test = test["ai_label"].to_numpy().ravel()

    model = LogisticRegression()

    print("Training...")
    model.fit(x_train, y_train)

    print("\nDev:")
    dev_metrics = evaluate(model, x_dev, y_dev)

    for name, value in dev_metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nTest:")
    test_metrics = evaluate(model, x_test, y_test)

    for name, value in test_metrics.items():
        print(f"{name}: {value:.4f}")

    results = {
        "model": "Logistic Regression length-only",
        "dev": dev_metrics,
        "test": test_metrics,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)
    print(f"\nResults saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
