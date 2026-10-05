import json

import pandas as pd

DATA_PATH = "data/semeval_task8_A.parquet"
RESULTS_PATH = "results/dataset_analysis.json"


def print_section(title):
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def analyze_basic_info(df, results):
    print_section("BASIC DATASET INFORMATION")

    print("Shape:")
    print(df.shape)

    print()
    print("Columns:")
    print(list(df.columns))

    print()
    print("Data types:")
    print(df.dtypes)

    results["shape"] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
    }

    results["columns"] = list(df.columns)

    results["dtypes"] = {
        column: str(dtype)
        for column, dtype in df.dtypes.items()
    }


def analyze_missing_values(df, results):
    print_section("MISSING VALUES")

    missing = df.isnull().sum()

    print(missing)

    results["missing_values"] = {
        str(column): int(value)
        for column, value in missing.items()
    }


def analyze_label_distribution(df, results):
    print_section("LABEL DISTRIBUTION")

    counts = df["ai_label"].value_counts().sort_index()
    percentages = (
            df["ai_label"]
            .value_counts(normalize=True)
            .sort_index()
            * 100
    )

    print("Counts:")
    print(counts)

    print()
    print("Percentages:")
    print(percentages)

    results["label_distribution"] = {
        str(label): {
            "count": int(counts[label]),
            "percentage": float(percentages[label]),
        }
        for label in counts.index
    }


def analyze_split_distribution(df, results):
    print_section("SPLIT DISTRIBUTION")

    counts = df["split"].value_counts()
    percentages = (
            df["split"]
            .value_counts(normalize=True)
            * 100
    )

    print("Counts:")
    print(counts)

    print()
    print("Percentages:")
    print(percentages)

    results["split_distribution"] = {
        str(split): {
            "count": int(counts[split]),
            "percentage": float(percentages[split]),
        }
        for split in counts.index
    }


def analyze_label_by_split(df, results):
    print_section("LABEL DISTRIBUTION BY SPLIT")

    table = pd.crosstab(
        df["split"],
        df["ai_label"],
    )

    print(table)

    percentages = pd.crosstab(
        df["split"],
        df["ai_label"],
        normalize="index",
    ) * 100

    print()
    print("Percentages:")
    print(percentages)

    results["label_by_split"] = {
        str(index): {
            str(key): int(value)
            for key, value in row.items()
        }
        for index, row in table.to_dict(orient="index").items()
    }

    results["label_percentage_by_split"] = {
        str(index): {
            str(key): float(value)
            for key, value in row.items()
        }
        for index, row in percentages.to_dict(
            orient="index"
        ).items()
    }


def analyze_text_length(df, results):
    print_section("TEXT LENGTH")

    text_length = df["text"].astype(str).str.len()

    statistics = text_length.describe()

    print(statistics)

    results["text_length"] = {
        str(key): float(value)
        for key, value in statistics.items()
    }


def analyze_text_length_by_split(df, results):
    print_section("TEXT LENGTH BY SPLIT")

    df = df.copy()
    df["text_length"] = df["text"].astype(str).str.len()

    statistics = (
        df.groupby("split")["text_length"]
        .describe()
    )

    print(statistics)

    results["text_length_by_split"] = {
        str(index): {
            str(key): float(value)
            for key, value in row.items()
        }
        for index, row in statistics.to_dict(
            orient="index"
        ).items()
    }


def analyze_text_length_by_label(df, results):
    print_section("TEXT LENGTH BY LABEL")

    df = df.copy()
    df["text_length"] = df["text"].astype(str).str.len()

    statistics = (
        df.groupby("ai_label")["text_length"]
        .describe()
    )

    print(statistics)

    results["text_length_by_label"] = {
        str(index): {
            str(key): float(value)
            for key, value in row.items()
        }
        for index, row in statistics.to_dict(
            orient="index"
        ).items()
    }


def analyze_text_length_by_split_and_label(
        df,
        results,
):
    print_section(
        "TEXT LENGTH BY SPLIT AND LABEL"
    )

    df = df.copy()
    df["text_length"] = df["text"].astype(str).str.len()

    statistics = (
        df.groupby(
            ["split", "ai_label"]
        )["text_length"]
        .describe()
    )

    print(statistics)

    results["text_length_by_split_and_label"] = {
        str(index): {
            str(key): float(value)
            for key, value in row.items()
        }
        for index, row in statistics.to_dict(
            orient="index"
        ).items()
    }


def analyze_top_level_source(df, results):
    print_section("TOP-LEVEL SOURCE")

    counts = df["source"].value_counts(
        dropna=False
    )

    print(counts)

    results["source"] = {
        str(key): int(value)
        for key, value in counts.items()
    }


def analyze_source_by_split(df, results):
    print_section("SOURCE BY SPLIT")

    table = pd.crosstab(
        df["split"],
        df["source"],
    )

    print(table)

    results["sources_by_split"] = {
        str(index): {
            str(key): int(value)
            for key, value in row.items()
        }
        for index, row in table.to_dict(
            orient="index"
        ).items()
    }


def analyze_source_by_label(df, results):
    print_section("SOURCE BY LABEL")

    table = pd.crosstab(
        df["ai_label"],
        df["source"],
    )

    print(table)

    results["sources_by_label"] = {
        str(index): {
            str(key): int(value)
            for key, value in row.items()
        }
        for index, row in table.to_dict(
            orient="index"
        ).items()
    }


def analyze_task(df, results):
    print_section("TASK")

    counts = df["task"].value_counts(
        dropna=False
    )

    print(counts)

    results["task"] = {
        str(key): int(value)
        for key, value in counts.items()
    }


def analyze_features(df, results):
    print_section("FEATURES COLUMN")

    non_null = int(df["features"].notna().sum())
    null = int(df["features"].isna().sum())

    print("Non-null:", non_null)
    print("Null:", null)

    results["features"] = {
        "non_null": non_null,
        "null": null,
    }


def analyze_meta_structure(df, results):
    print_section("META STRUCTURE")

    parsed_meta = []

    for value in df["meta"]:
        if isinstance(value, str):
            try:
                parsed_meta.append(json.loads(value))
            except json.JSONDecodeError:
                parsed_meta.append({})
        elif isinstance(value, dict):
            parsed_meta.append(value)
        else:
            parsed_meta.append({})

    meta_df = pd.json_normalize(parsed_meta)

    print("Meta columns:")
    print(list(meta_df.columns))

    print()
    print("Meta shape:")
    print(meta_df.shape)

    results["meta_fields"] = list(meta_df.columns)

    results["meta_shape"] = {
        "rows": int(meta_df.shape[0]),
        "columns": int(meta_df.shape[1]),
    }

    return meta_df


def analyze_meta_fields(
        meta_df,
        results,
):
    print_section("META FIELDS")

    results["meta_distributions"] = {}

    for column in meta_df.columns:
        print()
        print("-" * 80)
        print(f"META FIELD: {column}")
        print("-" * 80)

        counts = meta_df[column].value_counts(
            dropna=False
        )

        print(counts.head(30))

        results["meta_distributions"][column] = {
            str(key): int(value)
            for key, value in counts.items()
        }


def analyze_meta_by_split_and_label(
        df,
        meta_df,
        results,
):
    print_section(
        "META DISTRIBUTION BY SPLIT AND LABEL"
    )

    combined = pd.concat(
        [
            df[
                [
                    "split",
                    "ai_label",
                ]
            ].reset_index(drop=True),
            meta_df.reset_index(drop=True),
        ],
        axis=1,
    )

    results["meta_by_split_and_label"] = {}

    fields = [
        "source",
        "model",
        "domain",
        "text_source",
    ]

    for column in fields:
        if column not in combined.columns:
            continue

        print()
        print("=" * 80)
        print(f"META FIELD: {column}")
        print("=" * 80)

        table = pd.crosstab(
            [
                combined["split"],
                combined["ai_label"],
            ],
            combined[column],
        )

        print(table)

        results["meta_by_split_and_label"][column] = {
            str(index): {
                str(key): int(value)
                for key, value in row.items()
            }
            for index, row in table.to_dict(
                orient="index"
            ).items()
        }


def analyze_duplicates(df, results):
    print_section("DUPLICATE TEXTS")

    duplicated_mask = df["text"].duplicated(
        keep=False
    )

    duplicate_rows = int(
        duplicated_mask.sum()
    )

    unique_texts = int(
        df["text"].nunique()
    )

    total_rows = int(len(df))

    duplicate_extra_rows = (
            total_rows - unique_texts
    )

    print("Total rows:", total_rows)
    print("Unique texts:", unique_texts)
    print("Rows belonging to duplicated texts:", duplicate_rows)
    print("Duplicate extra rows:", duplicate_extra_rows)

    results["duplicates"] = {
        "total_rows": total_rows,
        "unique_texts": unique_texts,
        "rows_belonging_to_duplicated_texts": duplicate_rows,
        "duplicate_extra_rows": duplicate_extra_rows,
    }


def analyze_split_intersections(df, results):
    print_section("EXACT TEXT INTERSECTIONS BETWEEN SPLITS")

    splits = [
        "train",
        "dev",
        "test",
    ]

    results["split_intersections"] = {}

    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            split_a = splits[i]
            split_b = splits[j]

            texts_a = set(
                df.loc[
                    df["split"] == split_a,
                    "text",
                ]
            )

            texts_b = set(
                df.loc[
                    df["split"] == split_b,
                    "text",
                ]
            )

            intersection = texts_a.intersection(
                texts_b
            )

            key = f"{split_a}_vs_{split_b}"

            print(
                f"{split_a} ∩ {split_b}: "
                f"{len(intersection)}"
            )

            results["split_intersections"][key] = (
                int(len(intersection))
            )


def analyze_longest_texts(df, results):
    print_section("LONGEST TEXTS")

    temp = df.copy()

    temp["text_length"] = (
        temp["text"]
        .astype(str)
        .str.len()
    )

    longest = (
        temp.sort_values(
            "text_length",
            ascending=False,
        )
        .head(10)
    )

    columns = [
        "id",
        "split",
        "ai_label",
        "text_length",
    ]

    if "source" in longest.columns:
        columns.append("source")

    print(
        longest[columns].to_string(
            index=False
        )
    )

    results["longest_texts"] = []

    for _, row in longest.iterrows():
        results["longest_texts"].append(
            {
                "id": str(row["id"]),
                "split": str(row["split"]),
                "ai_label": int(row["ai_label"]),
                "text_length": int(
                    row["text_length"]
                ),
                "source": str(row["source"]),
            }
        )


def create_summary(df, results):
    print_section("SUMMARY")

    summary = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "human": int(
            (df["ai_label"] == 0).sum()
        ),
        "ai_generated": int(
            (df["ai_label"] == 1).sum()
        ),
        "train": int(
            (df["split"] == "train").sum()
        ),
        "dev": int(
            (df["split"] == "dev").sum()
        ),
        "test": int(
            (df["split"] == "test").sum()
        ),
        "unique_texts": int(
            df["text"].nunique()
        ),
    }

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False,
        )
    )

    results["summary"] = summary


def main():
    print("Loading dataset...")

    df = pd.read_parquet(DATA_PATH)

    print(
        f"Loaded dataset: {DATA_PATH}"
    )

    results = {}

    # ------------------------------------------------------------------
    # BASIC DATASET ANALYSIS
    # ------------------------------------------------------------------

    analyze_basic_info(
        df,
        results,
    )

    analyze_missing_values(
        df,
        results,
    )

    analyze_label_distribution(
        df,
        results,
    )

    analyze_split_distribution(
        df,
        results,
    )

    analyze_label_by_split(
        df,
        results,
    )

    # ------------------------------------------------------------------
    # TEXT LENGTH ANALYSIS
    # ------------------------------------------------------------------

    analyze_text_length(
        df,
        results,
    )

    analyze_text_length_by_split(
        df,
        results,
    )

    analyze_text_length_by_label(
        df,
        results,
    )

    analyze_text_length_by_split_and_label(
        df,
        results,
    )

    # ------------------------------------------------------------------
    # TOP-LEVEL DATASET FIELDS
    # ------------------------------------------------------------------

    analyze_top_level_source(
        df,
        results,
    )

    analyze_source_by_split(
        df,
        results,
    )

    analyze_source_by_label(
        df,
        results,
    )

    analyze_task(
        df,
        results,
    )

    analyze_features(
        df,
        results,
    )

    # ------------------------------------------------------------------
    # META ANALYSIS
    # ------------------------------------------------------------------

    meta_df = analyze_meta_structure(
        df,
        results,
    )

    analyze_meta_fields(
        meta_df,
        results,
    )

    analyze_meta_by_split_and_label(
        df,
        meta_df,
        results,
    )

    # ------------------------------------------------------------------
    # DUPLICATES AND DATA LEAKAGE
    # ------------------------------------------------------------------

    analyze_duplicates(
        df,
        results,
    )

    analyze_split_intersections(
        df,
        results,
    )

    # ------------------------------------------------------------------
    # EXTREME VALUES
    # ------------------------------------------------------------------

    analyze_longest_texts(
        df,
        results,
    )

    # ------------------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------------------

    create_summary(
        df,
        results,
    )

    # ------------------------------------------------------------------
    # SAVE RESULTS
    # ------------------------------------------------------------------

    print_section("SAVING RESULTS")

    with open(
            RESULTS_PATH,
            "w",
            encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(
        f"Results saved to: {RESULTS_PATH}"
    )


if __name__ == "__main__":
    main()
