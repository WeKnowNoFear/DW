import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

DATA_PATH = "data/semeval_task8_A.parquet"

RESULTS_PATH = "results/deberta_20k_metrics_baseline.json"

CHECKPOINT_DIR = "results/deberta_checkpoints_20k"

MODEL_NAME = "microsoft/deberta-v3-base"

MAX_LENGTH = 256

BATCH_SIZE = 4

GRADIENT_ACCUMULATION_STEPS = 4

NUM_EPOCHS = 2

LEARNING_RATE = 5e-6

WARMUP_STEPS = 100

SEED = 42

TRAIN_SIZE = 20000

DEV_SIZE = 5000

TEST_SIZE = 5000


def tokenize_dataset(texts, tokenizer):
    return tokenizer(
        texts,
        truncation=True,
        max_length=MAX_LENGTH,
    )


def check_model_parameters(model, name):
    print()
    print("=" * 80)
    print(f"CHECKING MODEL PARAMETERS: {name}")
    print("=" * 80)

    print(
        "Model dtype:",
        next(model.parameters()).dtype,
    )

    print(
        "Classifier dtype:",
        model.classifier.weight.dtype,
    )

    print(
        "Model device:",
        next(model.parameters()).device,
    )

    total_params = 0
    nonfinite_params = 0

    for param_name, param in model.named_parameters():

        total_params += param.numel()

        if not torch.isfinite(param).all():
            nonfinite_params += 1

            print(
                "NON-FINITE PARAMETER:",
                param_name,
            )

    print(
        "Total parameters:",
        total_params,
    )

    print(
        "Parameters with NaN/Inf:",
        nonfinite_params,
    )

    if nonfinite_params == 0:
        print(
            "All model parameters are finite."
        )


def check_logits(model, dataset, index, name):
    print()
    print("=" * 80)
    print(f"CHECKING LOGITS: {name}")
    print("=" * 80)

    sample = dataset[index]

    sample_inputs = {
        key: value.unsqueeze(0)
        for key, value in sample.items()
        if key != "labels"
    }

    model_device = next(
        model.parameters()
    ).device

    sample_inputs = {
        key: value.to(model_device)
        for key, value in sample_inputs.items()
    }

    model.eval()

    with torch.no_grad():
        outputs = model(
            **sample_inputs
        )

    logits = outputs.logits

    print(
        "Logits dtype:",
        logits.dtype,
    )

    print(
        "Logits device:",
        logits.device,
    )

    print(
        "Logits:",
        logits.detach().cpu().numpy(),
    )

    print(
        "Logits finite:",
        torch.isfinite(logits).all().item(),
    )

    probabilities = torch.softmax(
        logits.float(),
        dim=1,
    )

    print(
        "Probabilities:",
        probabilities.detach().cpu().numpy(),
    )

    print(
        "Probabilities finite:",
        torch.isfinite(probabilities).all().item(),
    )


def manual_training_diagnostic(
        model,
        train_dataset,
        learning_rate,
        data_collator,
):
    print()
    print("=" * 80)
    print("MANUAL TRAINING STEP DIAGNOSTIC")
    print("=" * 80)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    model = model.float()
    model.to(device)

    print()
    print(
        "Model dtype after model.float():",
        next(model.parameters()).dtype,
    )

    print(
        "Classifier dtype:",
        model.classifier.weight.dtype,
    )

    batch_items = [
        train_dataset[i]
        for i in range(4)
    ]
    batch = data_collator(
        batch_items
    )

    batch = {
        key: value.to(device)
        for key, value in batch.items()
    }

    print()
    print("Batch labels:")

    print(
        batch["labels"]
    )

    print(
        "Labels dtype:",
        batch["labels"].dtype,
    )

    print(
        "Labels shape:",
        batch["labels"].shape,
    )

    print(
        "Unique labels:",
        torch.unique(
            batch["labels"]
        ),
    )

    print(
        "Input IDs shape:",
        batch["input_ids"].shape,
    )

    print(
        "Attention mask shape:",
        batch["attention_mask"].shape,
    )
    model.train()

    print()
    print(
        "Model dtype BEFORE forward:",
        next(model.parameters()).dtype,
    )

    print(
        "Classifier dtype BEFORE forward:",
        model.classifier.weight.dtype,
    )

    with torch.no_grad():

        before_logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        ).logits

    print()
    print("Logits BEFORE:")

    print(
        before_logits
    )

    print(
        "Logits dtype:",
        before_logits.dtype,
    )

    print(
        "Logits finite:",
        torch.isfinite(
            before_logits
        ).all().item(),
    )

    print(
        "Logits mean:",
        before_logits.mean().item(),
    )

    print(
        "Logits std:",
        before_logits.std().item(),
    )

    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
    )

    loss = outputs.loss

    print()
    print("Loss BEFORE BACKWARD:")

    print(
        loss.item()
    )

    print(
        "Loss dtype:",
        loss.dtype,
    )

    print(
        "Loss finite:",
        torch.isfinite(loss).item(),
    )

    model.zero_grad()

    loss.backward()

    print()
    print("GRADIENT CHECK")

    classifier = model.classifier

    print(
        "Classifier weight dtype:",
        classifier.weight.dtype,
    )

    if classifier.weight.grad is None:

        print(
            "ERROR: classifier.weight.grad is None"
        )

    else:

        grad = classifier.weight.grad

        print(
            "Classifier grad dtype:",
            grad.dtype,
        )

        print(
            "Classifier grad mean:",
            grad.mean().item(),
        )

        print(
            "Classifier grad std:",
            grad.std().item(),
        )

        print(
            "Classifier grad min:",
            grad.min().item(),
        )

        print(
            "Classifier grad max:",
            grad.max().item(),
        )

        print(
            "Classifier grad finite:",
            torch.isfinite(
                grad
            ).all().item(),
        )

        print(
            "Classifier grad norm:",
            grad.norm().item(),
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
    )

    old_weight = (
        classifier.weight
        .detach()
        .clone()
    )

    optimizer.step()

    new_weight = (
        classifier.weight
        .detach()
        .clone()
    )

    weight_difference = (
            new_weight - old_weight
    ).abs()

    print()
    print("OPTIMIZER STEP")

    print(
        "Weight changed:",
        not torch.equal(
            old_weight,
            new_weight,
        ),
    )

    print(
        "Maximum weight change:",
        weight_difference.max().item(),
    )

    print(
        "Mean weight change:",
        weight_difference.mean().item(),
    )

    print(
        "Weights finite:",
        torch.isfinite(
            new_weight
        ).all().item(),
    )

    with torch.no_grad():

        after_outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )

    print()
    print("AFTER OPTIMIZER STEP")

    print(
        "Loss:",
        after_outputs.loss.item(),
    )

    print(
        "Loss finite:",
        torch.isfinite(
            after_outputs.loss
        ).item(),
    )

    print(
        "Logits:"
    )

    print(
        after_outputs.logits
    )

    print(
        "Logits dtype:",
        after_outputs.logits.dtype,
    )

    print(
        "Logits finite:",
        torch.isfinite(
            after_outputs.logits
        ).all().item(),
    )

    print()
    print("=" * 80)
    print("END MANUAL TRAINING STEP DIAGNOSTIC")
    print("=" * 80)


def compute_metrics(eval_prediction):
    logits, labels = eval_prediction

    logits = np.asarray(logits)

    labels = np.asarray(labels)

    if not np.isfinite(logits).all():
        print()
        print("=" * 80)
        print("WARNING: NaN OR INF DETECTED IN MODEL LOGITS")
        print("=" * 80)

        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "roc_auc": 0.5,
            "matthews_corrcoef": 0.0,
        }

    probabilities = torch.softmax(
        torch.tensor(
            logits,
            dtype=torch.float32,
        ),
        dim=1,
    ).numpy()

    predictions = np.argmax(
        probabilities,
        axis=1,
    )

    ai_probabilities = (
        probabilities[:, 1]
    )

    return {
        "accuracy": float(
            accuracy_score(
                labels,
                predictions,
            )
        ),

        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                labels,
                ai_probabilities,
            )
        ),

        "matthews_corrcoef": float(
            matthews_corrcoef(
                labels,
                predictions,
            )
        ),
    }


def analyze_predictions(
        predictions,
        labels,
        name,
):
    print()
    print("=" * 80)
    print(f"PREDICTION ANALYSIS: {name}")
    print("=" * 80)

    logits = np.asarray(
        predictions
    )

    labels = np.asarray(
        labels
    )

    print(
        "Logits shape:",
        logits.shape,
    )

    print(
        "Logits finite:",
        np.isfinite(logits).all(),
    )

    probabilities = torch.softmax(
        torch.tensor(
            logits,
            dtype=torch.float32,
        ),
        dim=1,
    ).numpy()

    predicted_classes = np.argmax(
        probabilities,
        axis=1,
    )

    ai_probabilities = (
        probabilities[:, 1]
    )

    unique_classes, counts = np.unique(
        predicted_classes,
        return_counts=True,
    )

    print()
    print(
        "Predicted class distribution:"
    )

    for class_id, count in zip(
            unique_classes,
            counts,
    ):
        print(
            f"Class {class_id}: {count}"
        )

    print()
    print(
        "True class distribution:"
    )

    true_classes, true_counts = np.unique(
        labels,
        return_counts=True,
    )

    for class_id, count in zip(
            true_classes,
            true_counts,
    ):
        print(
            f"Class {class_id}: {count}"
        )

    print()

    print(
        "Mean P(AI):",
        float(
            ai_probabilities.mean()
        ),
    )

    print(
        "Min P(AI):",
        float(
            ai_probabilities.min()
        ),
    )

    print(
        "Max P(AI):",
        float(
            ai_probabilities.max()
        ),
    )

    print(
        "Std P(AI):",
        float(
            ai_probabilities.std()
        ),
    )


def stratified_sample(
        df,
        size,
):
    if size >= len(df):
        return df.copy()

    parts = []

    label_counts = (
        df["ai_label"]
        .value_counts()
    )

    for label, count in label_counts.items():
        sample_size = round(
            size * count / len(df)
        )

        part = df[
            df["ai_label"] == label
            ].sample(
            n=sample_size,
            random_state=SEED,
        )

        parts.append(part)

    result = pd.concat(
        parts,
        ignore_index=True,
    )

    if len(result) > size:

        result = result.sample(
            n=size,
            random_state=SEED,
        )

    elif len(result) < size:

        remaining = df[
            ~df["id"].isin(
                result["id"]
            )
        ]

        additional = remaining.sample(
            n=size - len(result),
            random_state=SEED,
        )

        result = pd.concat(
            [
                result,
                additional,
            ],
            ignore_index=True,
        )

    return (
        result
        .sample(
            frac=1,
            random_state=SEED,
        )
        .reset_index(drop=True)
    )


def main():
    print("=" * 80)
    print("DEBERTA BASELINE - 20K TRAINING RUN")
    print("=" * 80)

    print()

    print(
        "PyTorch:",
        torch.__version__,
    )

    print(
        "CUDA available:",
        torch.cuda.is_available(),
    )

    if not torch.cuda.is_available():

        print()
        print("=" * 80)
        print("WARNING: CUDA IS NOT AVAILABLE")
        print("Training will run on CPU.")
        print("=" * 80)

    else:

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    print()
    print("=" * 80)
    print("LOADING DATASET")
    print("=" * 80)

    df = pd.read_parquet(
        DATA_PATH
    )

    train_df = df[
        df["split"] == "train"
        ].copy()

    dev_df = df[
        df["split"] == "dev"
        ].copy()

    test_df = df[
        df["split"] == "test"
        ].copy()

    print(
        "Original train:",
        len(train_df),
    )

    print(
        "Original dev:",
        len(dev_df),
    )

    print(
        "Original test:",
        len(test_df),
    )

    print()
    print("=" * 80)
    print("REDUCING DATASET")
    print("=" * 80)

    train_df = stratified_sample(
        train_df,
        TRAIN_SIZE,
    )

    dev_df = stratified_sample(
        dev_df,
        DEV_SIZE,
    )

    test_df = stratified_sample(
        test_df,
        TEST_SIZE,
    )

    del df

    print(
        "Selected train:",
        len(train_df),
    )

    print(
        "Selected dev:",
        len(dev_df),
    )

    print(
        "Selected test:",
        len(test_df),
    )

    print()
    print(
        "Train label distribution:"
    )

    print(
        train_df["ai_label"]
        .value_counts()
        .sort_index()
    )

    print()
    print(
        "Dev label distribution:"
    )

    print(
        dev_df["ai_label"]
        .value_counts()
        .sort_index()
    )

    print()
    print(
        "Test label distribution:"
    )

    print(
        test_df["ai_label"]
        .value_counts()
        .sort_index()
    )

    train_texts = (
        train_df["text"]
        .astype(str)
        .tolist()
    )

    dev_texts = (
        dev_df["text"]
        .astype(str)
        .tolist()
    )

    test_texts = (
        test_df["text"]
        .astype(str)
        .tolist()
    )

    train_labels = (
        train_df["ai_label"]
        .astype(int)
        .tolist()
    )

    dev_labels = (
        dev_df["ai_label"]
        .astype(int)
        .tolist()
    )

    test_labels = (
        test_df["ai_label"]
        .astype(int)
        .tolist()
    )

    del train_df
    del dev_df
    del test_df

    print()
    print("=" * 80)
    print("LOADING TOKENIZER")
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    print(
        "Tokenizer loaded:",
        MODEL_NAME,
    )

    print()
    print("=" * 80)
    print("TOKENIZATION")
    print("=" * 80)

    start_time = time.time()

    train_encodings = tokenize_dataset(
        train_texts,
        tokenizer,
    )

    dev_encodings = tokenize_dataset(
        dev_texts,
        tokenizer,
    )

    test_encodings = tokenize_dataset(
        test_texts,
        tokenizer,
    )

    tokenization_time = (
            time.time() - start_time
    )

    print(
        f"Tokenization time: "
        f"{tokenization_time:.2f} sec"
    )

    del train_texts
    del dev_texts
    del test_texts

    class TextDataset(
        torch.utils.data.Dataset
    ):

        def __init__(
                self,
                encodings,
                labels,
        ):
            self.encodings = encodings
            self.labels = labels

        def __getitem__(
                self,
                index,
        ):
            item = {

                key: torch.tensor(
                    value[index]
                )

                for key, value
                in self.encodings.items()
            }

            item["labels"] = torch.tensor(
                self.labels[index],
                dtype=torch.long,
            )

            return item

        def __len__(self):
            return len(
                self.labels
            )

    train_dataset = TextDataset(
        train_encodings,
        train_labels,
    )

    dev_dataset = TextDataset(
        dev_encodings,
        dev_labels,
    )

    test_dataset = TextDataset(
        test_encodings,
        test_labels,
    )

    print()

    print(
        "Train examples:",
        len(train_dataset),
    )

    print(
        "Dev examples:",
        len(dev_dataset),
    )

    print(
        "Test examples:",
        len(test_dataset),
    )

    print()
    print("=" * 80)
    print("LOADING DEBERTA")
    print("=" * 80)

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            MODEL_NAME,
            num_labels=2,
            torch_dtype=torch.float32,
        )
    )

    model = model.float()

    print(
        "Model loaded:",
        MODEL_NAME,
    )

    print(
        "Model dtype:",
        next(model.parameters()).dtype,
    )

    check_model_parameters(
        model,
        "BEFORE TRAINING",
    )

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
    )

    check_logits(
        model,
        train_dataset,
        0,
        "BEFORE TRAINING",
    )

    # ========================================================================
    # MANUAL TRAINING STEP DIAGNOSTIC
    # ========================================================================

    # manual_training_diagnostic(
    #     model,
    #     train_dataset,
    #     LEARNING_RATE,
    #     data_collator,
    # )

    print()
    print("=" * 80)
    print("RELOADING CLEAN MODEL")
    print("=" * 80)

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            MODEL_NAME,
            num_labels=2,
            torch_dtype=torch.float32,
        )
    )

    model = model.float()

    print(
        "Clean model loaded."
    )

    print(
        "Clean model dtype:",
        next(model.parameters()).dtype,
    )

    check_model_parameters(
        model,
        "AFTER RELOAD",
    )

    print()
    print("=" * 80)
    print("TRAINING CONFIGURATION")
    print("=" * 80)

    print(
        "MAX_LENGTH:",
        MAX_LENGTH,
    )

    print(
        "BATCH_SIZE:",
        BATCH_SIZE,
    )

    print(
        "GRADIENT_ACCUMULATION_STEPS:",
        GRADIENT_ACCUMULATION_STEPS,
    )

    print(
        "EPOCHS:",
        NUM_EPOCHS,
    )

    print(
        "LEARNING_RATE:",
        LEARNING_RATE,
    )

    print(
        "WARMUP_STEPS:",
        WARMUP_STEPS,
    )

    print(
        "TRAIN_SIZE:",
        TRAIN_SIZE,
    )

    print(
        "DEV_SIZE:",
        DEV_SIZE,
    )

    print(
        "TEST_SIZE:",
        TEST_SIZE,
    )

    training_args = TrainingArguments(

        output_dir=CHECKPOINT_DIR,

        eval_strategy="epoch",

        save_strategy="epoch",

        learning_rate=LEARNING_RATE,

        per_device_train_batch_size=BATCH_SIZE,

        per_device_eval_batch_size=BATCH_SIZE,

        gradient_accumulation_steps=(
            GRADIENT_ACCUMULATION_STEPS
        ),

        num_train_epochs=NUM_EPOCHS,

        weight_decay=0.01,

        max_grad_norm=1.0,

        warmup_steps=WARMUP_STEPS,

        logging_steps=100,

        load_best_model_at_end=True,

        metric_for_best_model="f1",

        greater_is_better=True,

        fp16=False,

        bf16=False,

        optim="adamw_torch",

        report_to="none",

        seed=SEED,

        dataloader_num_workers=0,

        remove_unused_columns=False,
    )

    trainer = Trainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=dev_dataset,

        processing_class=tokenizer,

        data_collator=data_collator,

        compute_metrics=compute_metrics,
    )

    print()
    print("=" * 80)
    print("TRAINING")
    print("=" * 80)

    start_time = time.time()

    trainer.train()

    training_time = (
            time.time() - start_time
    )

    print()

    print(
        f"Training time: "
        f"{training_time:.2f} sec"
    )

    check_model_parameters(
        model,
        "AFTER TRAINING",
    )

    check_logits(
        model,
        train_dataset,
        0,
        "AFTER TRAINING",
    )

    print()
    print("=" * 80)
    print("OPTIMIZER STATE")
    print("=" * 80)

    try:

        current_lr = (
            trainer.optimizer
            .param_groups[0]["lr"]
        )

        print(
            "Current learning rate:",
            current_lr,
        )

    except Exception as error:

        print(
            "Could not read learning rate:",
            error,
        )

    print()
    print("=" * 80)
    print("DEV EVALUATION")
    print("=" * 80)

    dev_result = trainer.evaluate(
        eval_dataset=dev_dataset
    )

    print()

    for key, value in dev_result.items():
        print(
            f"{key}: {value}"
        )

    dev_output = trainer.predict(
        dev_dataset
    )

    analyze_predictions(
        dev_output.predictions,
        np.array(dev_labels),
        "DEV",
    )

    print()
    print("=" * 80)
    print("TEST EVALUATION")
    print("=" * 80)

    test_output = trainer.predict(
        test_dataset
    )

    test_metrics = compute_metrics(
        (
            test_output.predictions,
            np.array(test_labels),
        )
    )

    print()

    for key, value in test_metrics.items():
        print(
            f"{key}: {value}"
        )

    analyze_predictions(
        test_output.predictions,
        np.array(test_labels),
        "TEST",
    )

    results = {

        "model": MODEL_NAME,

        "max_length": MAX_LENGTH,

        "batch_size": BATCH_SIZE,

        "gradient_accumulation_steps": (
            GRADIENT_ACCUMULATION_STEPS
        ),

        "epochs": NUM_EPOCHS,

        "learning_rate": LEARNING_RATE,

        "warmup_steps": WARMUP_STEPS,

        "train_size": len(train_dataset),

        "dev_size": len(dev_dataset),

        "test_size": len(test_dataset),

        "tokenization_seconds": (
            float(tokenization_time)
        ),

        "training_seconds": (
            float(training_time)
        ),

        "dev": {

            key.replace(
                "eval_",
                ""
            ): float(value)

            for key, value
            in dev_result.items()

            if key.startswith("eval_")
        },

        "test": test_metrics,
    }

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

    print()
    print("=" * 80)
    print("RESULTS SAVED")
    print("=" * 80)

    print(
        RESULTS_PATH
    )


if __name__ == "__main__":
    main()
