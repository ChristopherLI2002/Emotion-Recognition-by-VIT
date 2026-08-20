"""Predict the emotion in a face image using the fine-tuned ViT model.

Usage:
    python predict.py path/to/image.jpg [more_images...]
    python predict.py --model ChristopherLi/vit-fer2013-emotion path/to/image.jpg

Models (Hub or local folder):
    ChristopherLi/vit-ckplus-emotion   (default) CK+, high accuracy on clean frontal faces
    ChristopherLi/vit-fer2013-emotion  FER2013, better for webcam / in-the-wild
"""
import sys

import torch
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

DEFAULT_MODEL_DIR = "ChristopherLi/vit-ckplus-emotion"


def main(image_paths, model_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = ViTImageProcessor.from_pretrained(model_dir)
    model = ViTForImageClassification.from_pretrained(model_dir).to(device).eval()

    for path in image_paths:
        image = Image.open(path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
        top = torch.argsort(probs, descending=True)
        print(f"\n{path}")
        print(f"  Prediction: {model.config.id2label[top[0].item()]}")
        for i in top.tolist():
            print(f"    {model.config.id2label[i]:<10} {probs[i].item():.1%}")


if __name__ == "__main__":
    args = sys.argv[1:]
    model_dir = DEFAULT_MODEL_DIR
    if "--model" in args:
        i = args.index("--model")
        model_dir = args[i + 1]
        del args[i:i + 2]
    if not args:
        print(__doc__)
        sys.exit(1)
    main(args, model_dir)
