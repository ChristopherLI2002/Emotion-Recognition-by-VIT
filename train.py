"""Fine-tune a Vision Transformer (ViT) on FER2013 for facial emotion recognition.

Dataset: abhilash88/fer2013-enhanced (Hugging Face) - 48x48 grayscale faces, 7 emotions.
Model:   google/vit-base-patch16-224-in21k
"""
import numpy as np
import torch
from PIL import Image
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from transformers import (
    ViTForImageClassification,
    ViTImageProcessor,
    Trainer,
    TrainingArguments,
)

DATASET_ID = "abhilash88/fer2013-enhanced"
MODEL_ID = "google/vit-base-patch16-224-in21k"
OUTPUT_DIR = "vit-emotion-checkpoints"
FINAL_MODEL_DIR = "vit-emotion-model"

ID2LABEL = {0: "angry", 1: "disgust", 2: "fear", 3: "happy", 4: "sad", 5: "surprise", 6: "neutral"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def main():
    print("CUDA available:", torch.cuda.is_available())

    ds = load_dataset(
        "parquet",
        data_files={
            "train": f"hf://datasets/{DATASET_ID}/data/train-00000-of-00001.parquet",
            "validation": f"hf://datasets/{DATASET_ID}/data/validation-00000-of-00001.parquet",
            "test": f"hf://datasets/{DATASET_ID}/data/test-00000-of-00001.parquet",
        },
    )
    ds = ds.select_columns(["image", "emotion"])

    processor = ViTImageProcessor.from_pretrained(MODEL_ID)
    image_mean = np.array(processor.image_mean, dtype=np.float32).reshape(3, 1, 1)
    image_std = np.array(processor.image_std, dtype=np.float32).reshape(3, 1, 1)
    size = processor.size["height"]

    def to_pixel_values(pixel_grid, train):
        img = Image.fromarray(np.array(pixel_grid, dtype=np.uint8), mode="L")
        if train and np.random.rand() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        img = img.resize((size, size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.stack([arr] * 3, axis=0)  # grayscale -> 3 channels
        arr = (arr - image_mean) / image_std
        return torch.from_numpy(arr)

    def make_transform(train):
        def transform(batch):
            batch["pixel_values"] = [to_pixel_values(g, train) for g in batch["image"]]
            batch["labels"] = batch["emotion"]
            return batch
        return transform

    ds["train"].set_transform(make_transform(train=True))
    ds["validation"].set_transform(make_transform(train=False))
    ds["test"].set_transform(make_transform(train=False))

    def collate_fn(examples):
        return {
            "pixel_values": torch.stack([e["pixel_values"] for e in examples]),
            "labels": torch.tensor([e["labels"] for e in examples], dtype=torch.long),
        }

    def compute_metrics(eval_pred):
        preds = np.argmax(eval_pred.predictions, axis=1)
        labels = eval_pred.label_ids
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro"),
        }

    model = ViTForImageClassification.from_pretrained(
        MODEL_ID,
        num_labels=len(ID2LABEL),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        per_device_eval_batch_size=32,
        learning_rate=5e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        fp16=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=50,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    print("\n=== Test set evaluation ===")
    test_output = trainer.predict(ds["test"])
    print(test_output.metrics)

    preds = np.argmax(test_output.predictions, axis=1)
    labels = test_output.label_ids
    names = [ID2LABEL[i] for i in range(len(ID2LABEL))]
    report = classification_report(labels, preds, target_names=names, digits=3)
    cm = confusion_matrix(labels, preds)
    print(report)
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)

    trainer.save_model(FINAL_MODEL_DIR)
    processor.save_pretrained(FINAL_MODEL_DIR)
    with open("test_results.txt", "w") as f:
        f.write(f"Test metrics: {test_output.metrics}\n\n{report}\n\nConfusion matrix (rows=true, cols=pred), order {names}:\n{np.array2string(cm)}\n")
    print(f"\nModel saved to ./{FINAL_MODEL_DIR}, test report in test_results.txt")


if __name__ == "__main__":
    main()
