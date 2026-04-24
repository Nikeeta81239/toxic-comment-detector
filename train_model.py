import os
import pandas as pd
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score


def main():

    # -------------------------
    # GPU CHECK
    # -------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -------------------------
    # Load dataset
    # -------------------------
    df = pd.read_csv("dataset/toxic_comments.csv")

    label_cols = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    df["labels"] = df[label_cols].astype(np.float32).values.tolist()

    train_df, val_df = train_test_split(df, test_size=0.1, random_state=42)

    train_dataset = Dataset.from_pandas(train_df[["comment_text", "labels"]])
    val_dataset = Dataset.from_pandas(val_df[["comment_text", "labels"]])

    # -------------------------
    # Fast Model
    # -------------------------
    model_name = "distilbert-base-multilingual-cased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(example):
        return tokenizer(
            example["comment_text"],
            truncation=True,
            max_length=128
        )

    train_dataset = train_dataset.map(tokenize, batched=True, remove_columns=["comment_text"])
    val_dataset = val_dataset.map(tokenize, batched=True, remove_columns=["comment_text"])

    train_dataset.set_format("torch")
    val_dataset.set_format("torch")

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # -------------------------
    # Model
    # -------------------------
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=6,
        problem_type="multi_label_classification"
    )

    # Move model to GPU manually (important)
    model.to(device)

    # -------------------------
    # Metrics
    # -------------------------
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = torch.sigmoid(torch.tensor(logits))
        preds = (probs > 0.5).int().numpy()
        return {"f1": f1_score(labels, preds, average="micro")}

    # -------------------------
    # Training Arguments
    # -------------------------
    training_args = TrainingArguments(
        output_dir="./results",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        num_train_epochs=1,
        weight_decay=0.01,
        logging_dir="./logs",
        load_best_model_at_end=True,
        fp16=True  # GPU acceleration
    )

    # -------------------------
    # Trainer
    # -------------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    trainer.train()

    trainer.save_model("toxic_fast_model")
    tokenizer.save_pretrained("toxic_fast_model")


if __name__ == "__main__":
    main()