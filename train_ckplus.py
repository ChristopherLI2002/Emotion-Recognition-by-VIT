"""Fine-tune the ViT emotion model on CK+ (lab-quality dataset) for high accuracy.

Dataset: AlirezaF138/ckplus-dataset (CK+48) - 981 images, 7 emotion classes.
Init:    ./vit-emotion-model (our FER2013 fine-tune) so the encoder already
         understands facial emotions; falls back to the base ViT if absent.
"""
import os

import numpy as np
import torch
from PIL import Image
from datasets import load_dataset, ClassLabel
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from transformers import (
    ViTForImageClassification,
    ViTImageProcessor,
    Trainer,
    TrainingArguments,
)

DATASET_ID = "AlirezaF138/ckplus-dataset"
INIT_MODEL = "vit-emotion-model" if os.path.isdir("vit-emotion-model") else "google/vit-base-patch16-224-in21k"
OUTPUT_DIR = "vit-ckplus-checkpoints"
FINAL_MODEL_DIR = "vit-emotion-ckplus-model"
SEED = 42


def main():
    ds = load_dataset(DATASET_ID)["train"]

    names = sorted(set(ds["label"]))
    print("Classes:", names)
    id2label = dict(enumerate(names))
    label2id = {v: k for k, v in id2label.items()}
    ds = ds.map(lambda x: {"labels": label2id[x["label"]]}, remove_columns=["label", "file"])
    ds = ds.cast_column("labels", ClassLabel(names=names))

    # Stratified 80/10/10 split
    split = ds.train_test_split(test_size=0.2, seed=SEED, stratify_by_column="labels")
    holdout = split["test"].train_test_split(test_size=0.5, seed=SEED, stratify_by_column="labels")
    train_ds, val_ds, test_ds = split["train"], holdout["train"], holdout["test"]
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    processor = ViTImageProcessor.from_pretrained(INIT_MODEL)
    image_mean = np.array(processor.image_mean, dtype=np.float32).reshape(3, 1, 1)
    image_std = np.array(processor.image_std, dtype=np.float32).reshape(3, 1, 1)
    size = processor.size["height"]

    def to_pixel_values(img, train):
        img = img.convert("L")
        if train and np.random.rand() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        img = img.resize((size, size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.stack([arr] * 3, axis=0)
        arr = (arr - image_mean) / image_std
        return torch.from_numpy(arr)

    def make_transform(train):
        def transform(batch):
            batch["pixel_values"] = [to_pixel_values(img, train) for img in batch["image"]]
            return batch
        return transform

    train_ds.set_transform(make_transform(True))
    val_ds.set_transform(make_transform(False))
    test_ds.set_transform(make_transform(False))

    def collate_fn(examples):
        return {
            "pixel_values": torch.stack([e["pixel_values"] for e in examples]),
            "labels": torch.tensor([e["labels"] for e in examples], dtype=torch.long),
        }

    def compute_metrics(eval_pred):
        preds = np.argmax(eval_pred.predictions, axis=1)
        return {
            "accuracy": accuracy_score(eval_pred.label_ids, preds),
            "f1_macro": f1_score(eval_pred.label_ids, preds, average="macro"),
        }

    print("Initializing from:", INIT_MODEL)
    model = ViTForImageClassification.from_pretrained(
        INIT_MODEL,
        num_labels=len(names),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=10,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        per_device_eval_batch_size=32,
        learning_rate=3e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        fp16=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=10,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=SEED,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    print("\n=== Test set evaluation ===")
    test_output = trainer.predict(test_ds)
    print(test_output.metrics)

    preds = np.argmax(test_output.predictions, axis=1)
    labels = test_output.label_ids
    report = classification_report(labels, preds, target_names=names, digits=3)
    cm = confusion_matrix(labels, preds)
    print(report)
    print(cm)

    trainer.save_model(FINAL_MODEL_DIR)
    processor.save_pretrained(FINAL_MODEL_DIR)
    with open("ckplus_test_results.txt", "w") as f:
        f.write(f"Init model: {INIT_MODEL}\nTest metrics: {test_output.metrics}\n\n{report}\n\nConfusion matrix (rows=true, cols=pred), order {names}:\n{np.array2string(cm)}\n")
    print(f"\nModel saved to ./{FINAL_MODEL_DIR}, report in ckplus_test_results.txt")


if __name__ == "__main__":
    main()
