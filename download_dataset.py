"""Download the FER2013 facial emotion dataset from Hugging Face and print its structure."""
from datasets import load_dataset

DATASET_ID = "abhilash88/fer2013-enhanced"

ds = load_dataset(
    "parquet",
    data_files={
        "train": f"hf://datasets/{DATASET_ID}/data/train-00000-of-00001.parquet",
        "validation": f"hf://datasets/{DATASET_ID}/data/validation-00000-of-00001.parquet",
        "test": f"hf://datasets/{DATASET_ID}/data/test-00000-of-00001.parquet",
    },
)
print(ds)
sample = ds["train"][0]
print("Sample keys:", list(sample.keys()))
img = sample["image"]
print("Image type:", type(img), getattr(img, "mode", None), getattr(img, "size", None))
print("Emotion:", sample.get("emotion"), sample.get("emotion_name"))
