# Emotion Recognition with ViT

Facial emotion recognition by fine-tuning a Vision Transformer (`google/vit-base-patch16-224-in21k`).

Two trained models are produced:

| Model | Dataset | Test accuracy | Best for |
|---|---|---|---|
| `vit-emotion-model` | FER2013 (in-the-wild, noisy) | 69.4% | Real-world / webcam faces |
| `vit-emotion-ckplus-model` | CK+ (lab-controlled) | **98.0%** | Clean, frontal, posed faces |

Note: FER2013 accuracy is bounded by label noise (human agreement is only ~65%, published SOTA ~76%). The 98% CK+ model meets the >95% target on a clean benchmark, but CK+ test images are frames from the same recording sessions as training, so expect lower accuracy on out-of-distribution faces.

## Dataset

[abhilash88/fer2013-enhanced](https://huggingface.co/datasets/abhilash88/fer2013-enhanced) on Hugging Face — a cleaned version of the classic FER2013 benchmark:

- 25,117 train / 5,380 validation / 5,390 test images
- 48×48 grayscale face crops
- 7 classes: `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`

The dataset downloads automatically on first run (cached under `~/.cache/huggingface`).

## Setup

```bash
pip install -r requirements.txt
```

Requires a CUDA-capable GPU for reasonable training time (tested on an RTX 3060 Laptop 6GB; batch size is tuned to fit in 6GB VRAM).

For the high-accuracy model: [AlirezaF138/ckplus-dataset](https://huggingface.co/datasets/AlirezaF138/ckplus-dataset) (CK+48) — 981 lab-quality 48×48 face crops, 7 classes: `anger`, `contempt`, `disgust`, `fear`, `happy`, `sadness`, `surprise`, split 80/10/10 stratified.

## Training

```bash
python train.py          # FER2013 model (~1-2h on RTX 3060 6GB)
python train_ckplus.py   # CK+ model, initialized from the FER2013 model (~2 min)
```

- Fine-tunes all ViT weights for 3 epochs (fp16, effective batch size 32, lr 5e-5 with warmup).
- Grayscale images are resized to 224×224 and replicated to 3 channels; random horizontal flip is used as augmentation.
- The best checkpoint (by validation accuracy) is saved to `vit-emotion-model/`, and the test-set classification report and confusion matrix are written to `test_results.txt`.

## Real-time webcam app

```bash
python webcam_app.py                                   # FER2013 model (recommended for webcam)
python webcam_app.py --model vit-emotion-ckplus-model  # CK+ model
python webcam_app.py --camera 1                        # different camera index
```

Opens a mirrored live view that detects your face (OpenCV Haar cascade), classifies it with the ViT model on the GPU, and overlays the current emotion, per-class probability bars, and FPS. Predictions are exponentially smoothed to avoid label flicker. Press **Q** or **ESC** to quit.

## Inference

```bash
python predict.py path/to/face.jpg                                  # FER2013 model
python predict.py --model vit-emotion-ckplus-model path/to/face.jpg # CK+ model
```

Prints the predicted emotion with per-class probabilities. Works best on cropped face images.

## Files

| File | Purpose |
|---|---|
| `train.py` | Fine-tunes ViT on FER2013, evaluates on test set |
| `train_ckplus.py` | Fine-tunes further on CK+ for >95% accuracy |
| `webcam_app.py` | Real-time webcam emotion recognition |
| `predict.py` | Classify emotions in your own images |
| `download_dataset.py` | Standalone dataset download / inspection |
| `vit-emotion-model/` | FER2013 model + processor |
| `vit-emotion-ckplus-model/` | CK+ model + processor |
| `test_results.txt`, `ckplus_test_results.txt` | Test metrics, per-class reports, confusion matrices |
