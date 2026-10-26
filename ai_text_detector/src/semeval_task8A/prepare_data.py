import json
import os

import pandas as pd

DATA_PATH = "data/semeval_task8_A.parquet"
RESULTS_PATH = "results/dataset_analyze.json"


def make_json_serializable(obj):
    if isinstance(obj, dict):
        return {
            str(key): make_json_serializable(value)
            for key, value in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        return [make_json_serializable(value) for value in obj]

    if hasattr(obj, "item"):
        return obj.item()

    return obj


def main():
    df = pd.read_parquet(DATA_PATH)

    results = {}

    print("Shape:", df.shape)
    results["shape"] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1])
    }

    print("\nColumns:")
    print(df.columns.tolist())
    results["columns"] = df.columns.tolist()

    print("\nMissing values:")
    missing_values = df[["text", "ai_label"]].isna().sum()
    print(missing_values)

    results["missing_values"] = {
        column: int(value)
        for column, value in missing_values.items()
    }

    print("\nAI label distribution:")
    ai_label_distribution = df["ai_label"].value_counts(dropna=False)
    print(ai_label_distribution)

    results["ai_label_distribution"] = {
        str(key): int(value)
        for key, value in ai_label_distribution.items()
    }

    print("\nAI label percentages:")
    ai_label_percentages = (
            df["ai_label"]
            .value_counts(normalize=True, dropna=False) * 100
    )
    print(ai_label_percentages)

    results["ai_label_percentages"] = {
        str(key): float(value)
        for key, value in ai_label_percentages.items()
    }

    print("\nSplit distribution:")
    split_distribution = df["split"].value_counts()
    print(split_distribution)

    results["split_distribution"] = {
        str(key): int(value)
        for key, value in split_distribution.items()
    }

    print("\nText length statistics:")
    text_lengths = df["text"].fillna("").astype(str).str.len()
    text_length_stats = text_lengths.describe()
    print(text_length_stats)

    results["text_length_statistics"] = {
        str(key): float(value)
        for key, value in text_length_stats.items()
    }

    print("\nEmpty texts:")
    empty_texts = int((text_lengths == 0).sum())
    print(empty_texts)

    results["empty_texts"] = empty_texts

    print("\nDuplicate texts:")
    duplicate_texts = int(df["text"].duplicated().sum())
    print(duplicate_texts)

    results["duplicate_texts"] = duplicate_texts

    print("\nAI label by split:")
    ai_label_by_split = pd.crosstab(
        df["split"],
        df["ai_label"],
        normalize="index"
    )
    print(ai_label_by_split)

    results["ai_label_by_split"] = ai_label_by_split.to_dict()

    print("\nSource by split:")
    source_by_split = pd.crosstab(
        df["split"],
        df["source"]
    )
    print(source_by_split)

    results["source_by_split"] = source_by_split.to_dict()

    print("\nTask by split:")
    task_by_split = pd.crosstab(
        df["split"],
        df["task"]
    )
    print(task_by_split)

    results["task_by_split"] = task_by_split.to_dict()

    train = df[df["split"] == "train"]
    dev = df[df["split"] == "dev"]
    test = df[df["split"] == "test"]

    print("\nDuplicate texts across splits:")

    train_texts = set(train["text"])
    dev_texts = set(dev["text"])
    test_texts = set(test["text"])

    train_dev = len(train_texts & dev_texts)
    train_test = len(train_texts & test_texts)
    dev_test = len(dev_texts & test_texts)

    print("Train ∩ Dev:", train_dev)
    print("Train ∩ Test:", train_test)
    print("Dev ∩ Test:", dev_test)

    results["duplicate_texts_across_splits"] = {
        "train_dev": train_dev,
        "train_test": train_test,
        "dev_test": dev_test
    }

    print("\nText length by split:")

    df["text_length"] = df["text"].astype(str).str.len()

    text_length_by_split = df.groupby("split")["text_length"].describe()
    print(text_length_by_split)

    results["text_length_by_split"] = {
        str(split): {
            str(stat): float(value)
            for stat, value in stats.items()
        }
        for split, stats in text_length_by_split.iterrows()
    }

    print("\nText length by AI label:")

    text_length_by_label = df.groupby("ai_label")["text_length"].describe()
    print(text_length_by_label)

    results["text_length_by_ai_label"] = {
        str(label): {
            str(stat): float(value)
            for stat, value in stats.items()
        }
        for label, stats in text_length_by_label.iterrows()
    }

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            make_json_serializable(results),
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
