# Emotion Recognition by ViT

Real-time facial emotion recognition using a fine-tuned Vision Transformer (`google/vit-base-patch16-224-in21k`), with a live webcam demo.

## Features

- Fine-tunes ViT on FER2013 (in-the-wild faces) and optionally CK+ (lab faces)
- Real-time webcam app with face detection, emotion overlay, and probability bars
- Single-image inference CLI
- CUDA fp16 training tuned for 6GB GPUs (tested on RTX 3060 Laptop)

## Results

| Model | Dataset | Test accuracy | Best for |
|---|---|---|---|
| `vit-emotion-model` | FER2013 | **69.4%** | Webcam / real-world faces |
| `vit-emotion-ckplus-model` | CK+ | **98.0%** | Clean, frontal, posed faces |

FER2013 is noisy (human agreement ~65%, published SOTA ~76%), so ~70% is a strong result. CK+ is a clean lab benchmark where >95% is realistic, but it does not transfer as well to messy webcam video.

## Quick start (webcam)

```bash
pip install -r requirements.txt
python train.py              # train the FER2013 model first (~1–2h on RTX 3060)
python webcam_app.py         # open live emotion recognition
```

Press **Q** or **ESC** to quit the webcam window.

```bash
python webcam_app.py --model vit-emotion-ckplus-model  # use CK+ model
python webcam_app.py --camera 1                        # select another camera
```

## Setup

```bash
pip install -r requirements.txt
```

A CUDA GPU is recommended for training and for smooth real-time inference. Models and checkpoints are gitignored (too large for GitHub); train locally or load your own weights into the folders below.

## Datasets

Both datasets download automatically from Hugging Face on first run (cached under `~/.cache/huggingface`).

### FER2013 Enhanced

[abhilash88/fer2013-enhanced](https://huggingface.co/datasets/abhilash88/fer2013-enhanced)

- 25,117 train / 5,380 val / 5,390 test
- 48×48 grayscale face crops
- Classes: `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`

### CK+

[AlirezaF138/ckplus-dataset](https://huggingface.co/datasets/AlirezaF138/ckplus-dataset)

- 981 lab-quality 48×48 face crops
- Classes: `anger`, `contempt`, `disgust`, `fear`, `happy`, `sadness`, `surprise`
- Stratified 80/10/10 split

Inspect the FER2013 download with:

```bash
python download_dataset.py
```

## Training

```bash
python train.py          # FER2013 → vit-emotion-model/ (~1–2h)
python train_ckplus.py   # CK+, init from FER2013 model (~2 min)
```

**FER2013 (`train.py`)**
- 3 epochs, fp16, effective batch size 32, lr `5e-5` with warmup
- Images resized to 224×224, grayscale replicated to 3 channels, random horizontal flip
- Best checkpoint saved to `vit-emotion-model/`; report in `test_results.txt`

**CK+ (`train_ckplus.py`)**
- 10 epochs, initialized from `vit-emotion-model/` when available
- Best checkpoint saved to `vit-emotion-ckplus-model/`; report in `ckplus_test_results.txt`

## Inference (single image)

```bash
python predict.py path/to/face.jpg
python predict.py --model vit-emotion-ckplus-model path/to/face.jpg
```

Prints the predicted emotion and per-class probabilities. Works best on cropped face images.

## Project structure

| Path | Description |
|---|---|
| `train.py` | Fine-tune ViT on FER2013 |
| `train_ckplus.py` | Fine-tune on CK+ for high accuracy |
| `webcam_app.py` | Real-time webcam emotion recognition |
| `predict.py` | Classify emotions in still images |
| `download_dataset.py` | Download / inspect FER2013 |
| `requirements.txt` | Python dependencies |
| `test_results.txt` | FER2013 test metrics & confusion matrix |
| `ckplus_test_results.txt` | CK+ test metrics & confusion matrix |
| `vit-emotion-model/` | Trained FER2013 model (local, not in git) |
| `vit-emotion-ckplus-model/` | Trained CK+ model (local, not in git) |

## Webcam app details

- Face detection: OpenCV Haar cascade
- Classification: ViT on GPU with the same grayscale preprocessing used in training
- Overlay: emotion label, confidence, per-class probability bars, FPS
- Predictions are exponentially smoothed to reduce label flicker

## License / data

Datasets are hosted on Hugging Face under their respective licenses. Cite FER2013 / CK+ if you use this work in research.
