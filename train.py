"""Fine-tune distilbert-base-uncased for sentiment classification.

Trains on the tiny bundled dataset (data/dataset.csv, 48 short labelled
reviews written for this demo) and saves the fine-tuned model + tokenizer
to ./model_output, where app.py picks it up automatically.

This is a smoke-scale training run (a few CPU minutes at most) meant to
demonstrate the full fine-tuning loop end to end, not to produce a
production model.

Usage:
    python train.py [--epochs 3] [--output model_output]
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

BASE_MODEL = "distilbert-base-uncased"
HERE = Path(__file__).parent


def load_dataset(path: Path) -> tuple[list[str], list[int]]:
    texts, labels = [], []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(row["text"])
            labels.append(int(row["label"]))
    return texts, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT on the demo dataset")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--output", default=str(HERE / "model_output"))
    parser.add_argument("--data", default=str(HERE / "data" / "dataset.csv"))
    args = parser.parse_args()

    import torch
    from torch.utils.data import Dataset
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer, Trainer, TrainingArguments)

    texts, labels = load_dataset(Path(args.data))
    combined = list(zip(texts, labels))
    random.Random(42).shuffle(combined)
    split = max(1, int(len(combined) * 0.85))
    train_rows, eval_rows = combined[:split], combined[split:]
    print(f"dataset: {len(train_rows)} train / {len(eval_rows)} eval rows")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    class SentimentDataset(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            text, label = self.rows[i]
            enc = tokenizer(text, truncation=True, max_length=64,
                            padding="max_length")
            enc["labels"] = label
            return {k: torch.tensor(v) for k, v in enc.items()}

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=2,
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1},
    )

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            eval_strategy="epoch",
            save_strategy="no",
            logging_steps=10,
            report_to=[],
            seed=42,
        ),
        train_dataset=SentimentDataset(train_rows),
        eval_dataset=SentimentDataset(eval_rows),
    )
    trainer.train()
    metrics = trainer.evaluate()
    print(f"eval metrics: {metrics}")

    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"saved fine-tuned model to {args.output}")


if __name__ == "__main__":
    main()
