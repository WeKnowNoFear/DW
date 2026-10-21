import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
)

DATA_PATH = "data/semeval_task8_A.parquet"

PREDICTIONS_PATH = "results/deberta_20k_predictions.npz"

OUTPUT_PATH = "results/deberta_20k_error_analysis_baseline.json"

SEED = 42

TRAIN_SIZE = 20000
DEV_SIZE = 5000
TEST_SIZE = 5000

THRESHOLD = 0.70


# ============================================================
# SAME SAMPLING LOGIC AS ORIGINAL THRESHOLD SCRIPT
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

    if len(result) > size:
        result = result.sample(
            n=size,
            random_state=SEED
        )

    elif len(result) < size:
        selected_ids = set(result["id"])

        remaining = df[
            ~df["id"].isin(selected_ids)
        ]

        extra = remaining.sample(
            n=size - len(result),
            random_state=SEED
        )

        result = pd.concat([
            result,
            extra
        ])

    result = result.sample(
        frac=1.0,
        random_state=SEED
    ).reset_index(drop=True)

    return result


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
        y_true,
        probabilities,
        threshold
):
    predictions = (
            probabilities >= threshold
    ).astype(int)

    return {
        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(
                y_true,
                predictions
            )
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "mcc": float(
            matthews_corrcoef(
                y_true,
                predictions
            )
        ),

        "confusion_matrix": (
            confusion_matrix(
                y_true,
                predictions
            ).tolist()
        ),
    }


# ============================================================
# ERROR EXAMPLES
# ============================================================

def get_error_examples(
        df,
        probabilities,
        threshold,
        error_type,
        n=20
):
    y_true = df["ai_label"].to_numpy()

    predictions = (
            probabilities >= threshold
    ).astype(int)

    if error_type == "false_positive":

        mask = (
                (predictions == 1)
                &
                (y_true == 0)
        )

        indices = np.where(mask)[0]

        # Самые уверенные ошибки:
        # human, но модель уверена, что это AI
        indices = sorted(
            indices,
            key=lambda i: probabilities[i],
            reverse=True
        )

    elif error_type == "false_negative":

        mask = (
                (predictions == 0)
                &
                (y_true == 1)
        )

        indices = np.where(mask)[0]

        # Самые уверенные ошибки:
        # AI, но модель уверена, что это human
        indices = sorted(
            indices,
            key=lambda i: probabilities[i]
        )

    else:
        raise ValueError(
            "Unknown error type"
        )

    examples = []

    for i in indices[:n]:
        text = str(
            df.iloc[i]["text"]
        )

        examples.append({
            "index": int(i),

            "id": str(
                df.iloc[i]["id"]
            ),

            "true_label": int(
                y_true[i]
            ),

            "predicted_label": int(
                predictions[i]
            ),

            "probability_ai": float(
                probabilities[i]
            ),

            "text_length": len(text),

            "source": str(
                df.iloc[i]["source"]
            ),

            "task": str(
                df.iloc[i]["task"]
            ),

            "text": text[:1500],
        })

    return examples


# ============================================================
# PROBABILITY DISTRIBUTION
# ============================================================

def probability_distribution(
        y_true,
        probabilities
):
    human = probabilities[
        y_true == 0
        ]

    ai = probabilities[
        y_true == 1
        ]

    return {
        "human": {
            "count": int(len(human)),
            "mean": float(np.mean(human)),
            "median": float(np.median(human)),
            "std": float(np.std(human)),
            "min": float(np.min(human)),
            "max": float(np.max(human)),
        },

        "ai": {
            "count": int(len(ai)),
            "mean": float(np.mean(ai)),
            "median": float(np.median(ai)),
            "std": float(np.std(ai)),
            "min": float(np.min(ai)),
            "max": float(np.max(ai)),
        },
    }


# ============================================================
# LENGTH ANALYSIS
# ============================================================

def length_analysis(
        df,
        probabilities,
        threshold
):
    y_true = df["ai_label"].to_numpy()

    predictions = (
            probabilities >= threshold
    ).astype(int)

    text_lengths = (
        df["text"]
        .astype(str)
        .str.len()
        .to_numpy()
    )

    result = {}

    masks = {
        "true_human": y_true == 0,

        "true_ai": y_true == 1,

        "true_human_correct": (
                (y_true == 0)
                &
                (predictions == 0)
        ),

        "human_false_positive": (
                (y_true == 0)
                &
                (predictions == 1)
        ),

        "true_ai_correct": (
                (y_true == 1)
                &
                (predictions == 1)
        ),

        "ai_false_negative": (
                (y_true == 1)
                &
                (predictions == 0)
        ),
    }

    for name, mask in masks.items():
        values = text_lengths[mask]

        result[name] = {
            "count": int(len(values)),

            "mean": float(
                np.mean(values)
            ) if len(values) else 0.0,

            "median": float(
                np.median(values)
            ) if len(values) else 0.0,

            "min": int(
                np.min(values)
            ) if len(values) else 0,

            "max": int(
                np.max(values)
            ) if len(values) else 0,
        }

    return result


# ============================================================
# SPLIT ANALYSIS
# ============================================================

def analyze_split(
        name,
        df,
        probabilities,
        labels
):
    predictions = (
            probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = (
        confusion_matrix(
            labels,
            predictions
        ).ravel()
    )

    metrics = calculate_metrics(
        labels,
        probabilities,
        THRESHOLD
    )

    result = {
        "name": name,

        "size": int(len(df)),

        "true_human": int(
            (labels == 0).sum()
        ),

        "true_ai": int(
            (labels == 1).sum()
        ),

        "predicted_human": int(
            (predictions == 0).sum()
        ),

        "predicted_ai": int(
            (predictions == 1).sum()
        ),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_positives": int(tp),

        "metrics": metrics,

        "probability_distribution":
            probability_distribution(
                labels,
                probabilities
            ),

        "length_analysis":
            length_analysis(
                df,
                probabilities,
                THRESHOLD
            ),

        "false_positive_examples":
            get_error_examples(
                df,
                probabilities,
                THRESHOLD,
                "false_positive",
                n=20
            ),

        "false_negative_examples":
            get_error_examples(
                df,
                probabilities,
                THRESHOLD,
                "false_negative",
                n=20
            ),
    }

    return result


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

def threshold_analysis(
        dev_labels,
        dev_probabilities,
        test_labels,
        test_probabilities
):
    results = []

    thresholds = np.arange(
        0.05,
        0.951,
        0.05
    )

    for threshold in thresholds:
        threshold = round(
            float(threshold),
            2
        )

        dev = calculate_metrics(
            dev_labels,
            dev_probabilities,
            threshold
        )

        test = calculate_metrics(
            test_labels,
            test_probabilities,
            threshold
        )

        results.append({
            "threshold": threshold,
            "dev": dev,
            "test": test,
        })

    return results


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("DeBERTa 20K ERROR ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print("\nLoading dataset...")

    df = pd.read_parquet(
        DATA_PATH
    )

    print(
        "Full dataset:",
        df.shape
    )

    # --------------------------------------------------------
    # RECREATE EXACT SAME DATA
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

    print(
        "Train:",
        len(train_df)
    )

    print(
        "Dev:",
        len(dev_df)
    )

    print(
        "Test:",
        len(test_df)
    )

    # --------------------------------------------------------
    # LOAD SAVED PREDICTIONS
    # --------------------------------------------------------

    print("\nLoading predictions...")

    data = np.load(
        PREDICTIONS_PATH
    )

    print(
        "Arrays:",
        data.files
    )

    dev_probabilities = data[
        "dev_probabilities"
    ]

    test_probabilities = data[
        "test_probabilities"
    ]

    dev_labels = data[
        "dev_labels"
    ]

    test_labels = data[
        "test_labels"
    ]

    print(
        "Dev probabilities:",
        dev_probabilities.shape
    )

    print(
        "Test probabilities:",
        test_probabilities.shape
    )

    # --------------------------------------------------------
    # IMPORTANT VALIDATION
    # --------------------------------------------------------

    print("\nChecking saved labels...")

    recreated_dev_labels = (
        dev_df["ai_label"]
        .to_numpy()
    )

    recreated_test_labels = (
        test_df["ai_label"]
        .to_numpy()
    )

    dev_labels_match = np.array_equal(
        dev_labels,
        recreated_dev_labels
    )

    test_labels_match = np.array_equal(
        test_labels,
        recreated_test_labels
    )

    print(
        "Dev labels match:",
        dev_labels_match
    )

    print(
        "Test labels match:",
        test_labels_match
    )

    if not dev_labels_match:
        print(
            "\nWARNING: DEV ORDER DOES NOT MATCH!"
        )

    if not test_labels_match:
        print(
            "\nWARNING: TEST ORDER DOES NOT MATCH!"
        )

    # --------------------------------------------------------
    # ANALYSIS
    # --------------------------------------------------------

    print("\nAnalyzing DEV...")

    dev_result = analyze_split(
        "dev",
        dev_df,
        dev_probabilities,
        dev_labels
    )

    print("Analyzing TEST...")

    test_result = analyze_split(
        "test",
        test_df,
        test_probabilities,
        test_labels
    )

    # --------------------------------------------------------
    # THRESHOLDS
    # --------------------------------------------------------

    threshold_results = threshold_analysis(
        dev_labels,
        dev_probabilities,
        test_labels,
        test_probabilities
    )

    # --------------------------------------------------------
    # BEST THRESHOLDS
    # --------------------------------------------------------

    best_f1 = max(
        threshold_results,
        key=lambda x: x["dev"]["f1"]
    )

    best_mcc = max(
        threshold_results,
        key=lambda x: x["dev"]["mcc"]
    )

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    result = {
        "model":
            "microsoft/deberta-v3-base",

        "training_size":
            TRAIN_SIZE,

        "dev_size":
            DEV_SIZE,

        "test_size":
            TEST_SIZE,

        "seed":
            SEED,

        "threshold":
            THRESHOLD,

        "label_order_check": {
            "dev_match":
                bool(dev_labels_match),

            "test_match":
                bool(test_labels_match),
        },

        "dev":
            dev_result,

        "test":
            test_result,

        "best_threshold_by_f1":
            best_f1,

        "best_threshold_by_mcc":
            best_mcc,

        "threshold_analysis":
            threshold_results,
    }

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    os.makedirs(
        os.path.dirname(
            OUTPUT_PATH
        ),
        exist_ok=True
    )

    with open(
            OUTPUT_PATH,
            "w",
            encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("RESULT")
    print("=" * 70)

    for split_result in [
        dev_result,
        test_result
    ]:
        print(
            f"\n{split_result['name'].upper()}"
        )

        print(
            "TN:",
            split_result[
                "true_negatives"
            ]
        )

        print(
            "FP:",
            split_result[
                "false_positives"
            ]
        )

        print(
            "FN:",
            split_result[
                "false_negatives"
            ]
        )

        print(
            "TP:",
            split_result[
                "true_positives"
            ]
        )

        metrics = (
            split_result["metrics"]
        )

        print(
            f"Accuracy:  "
            f"{metrics['accuracy']:.4f}"
        )

        print(
            f"Precision: "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"Recall:    "
            f"{metrics['recall']:.4f}"
        )

        print(
            f"F1:        "
            f"{metrics['f1']:.4f}"
        )

        print(
            f"MCC:       "
            f"{metrics['mcc']:.4f}"
        )

        distribution = (
            split_result[
                "probability_distribution"
            ]
        )

        print(
            "\nHuman P(AI):"
        )

        print(
            f"  mean   = "
            f"{distribution['human']['mean']:.4f}"
        )

        print(
            f"  median = "
            f"{distribution['human']['median']:.4f}"
        )

        print(
            "\nAI P(AI):"
        )

        print(
            f"  mean   = "
            f"{distribution['ai']['mean']:.4f}"
        )

        print(
            f"  median = "
            f"{distribution['ai']['median']:.4f}"
        )

    print("\n")
    print(
        "Best Dev threshold by F1:",
        best_f1["threshold"]
    )

    print(
        "Dev F1:",
        best_f1["dev"]["f1"]
    )

    print(
        "Dev MCC:",
        best_f1["dev"]["mcc"]
    )

    print(
        "\nBest Dev threshold by MCC:",
        best_mcc["threshold"]
    )

    print(
        "Dev F1:",
        best_mcc["dev"]["f1"]
    )

    print(
        "Dev MCC:",
        best_mcc["dev"]["mcc"]
    )

    print(
        "\nSaved:",
        OUTPUT_PATH
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
