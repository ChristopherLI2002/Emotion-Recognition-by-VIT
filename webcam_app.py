"""Real-time emotion recognition from your webcam.

Detects faces with OpenCV and classifies each face with the fine-tuned ViT model.
An overlay shows the detected emotion and live probability bars.

Usage:
    python webcam_app.py                                              # Hub FER2013 model (default)
    python webcam_app.py --model ChristopherLi/vit-ckplus-emotion
    python webcam_app.py --camera 1

Press Q or ESC to quit.
"""
import argparse
import time

import cv2
import numpy as np
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

EMOTION_COLORS = {
    "angry": (0, 0, 220), "anger": (0, 0, 220),
    "disgust": (0, 140, 90),
    "fear": (160, 60, 160),
    "happy": (0, 200, 255),
    "sad": (200, 120, 0), "sadness": (200, 120, 0),
    "surprise": (0, 220, 220),
    "neutral": (180, 180, 180),
    "contempt": (120, 120, 60),
}
SMOOTHING = 0.7  # EMA weight on previous probabilities, reduces label flicker


class EmotionClassifier:
    def __init__(self, model_dir):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = ViTImageProcessor.from_pretrained(model_dir)
        self.model = ViTForImageClassification.from_pretrained(model_dir).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.mean = np.array(processor.image_mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(processor.image_std, dtype=np.float32).reshape(3, 1, 1)
        self.size = processor.size["height"]

    @torch.no_grad()
    def predict(self, face_bgr):
        # Match training preprocessing: grayscale -> resize -> replicate to 3 channels -> normalize
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        arr = gray.astype(np.float32) / 255.0
        arr = np.stack([arr] * 3, axis=0)
        arr = (arr - self.mean) / self.std
        tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        if self.device == "cuda":
            tensor = tensor.half()
        logits = self.model(pixel_values=tensor).logits
        return torch.softmax(logits.float(), dim=-1)[0].cpu().numpy()


def draw_probability_bars(frame, labels, probs, origin=(10, 10), width=190):
    x0, y0 = origin
    row_h = 24
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0 - 6, y0 - 6), (x0 + width + 60, y0 + row_h * len(labels)), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    top = int(np.argmax(probs))
    for i, (name, p) in enumerate(zip(labels, probs)):
        y = y0 + i * row_h
        color = EMOTION_COLORS.get(name, (200, 200, 200))
        thickness = 2 if i == top else 1
        cv2.putText(frame, f"{name}", (x0, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), thickness)
        bar_x = x0 + 80
        cv2.rectangle(frame, (bar_x, y + 4), (bar_x + width - 80, y + 16), (70, 70, 70), 1)
        cv2.rectangle(frame, (bar_x, y + 4), (bar_x + int((width - 80) * p), y + 16), color, -1)
        cv2.putText(frame, f"{p:.0%}", (bar_x + width - 72, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)


def main():
    parser = argparse.ArgumentParser(description="Real-time webcam emotion recognition")
    parser.add_argument(
        "--model",
        default="ChristopherLi/vit-fer2013-emotion",
        help="local model dir or Hugging Face Hub id",
    )
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    args = parser.parse_args()

    print(f"Loading model from {args.model} ...")
    clf = EmotionClassifier(args.model)
    print(f"Running on {clf.device}. Classes: {clf.labels}")

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}. Try --camera 1 (or check camera permissions).")

    smoothed = None
    fps, t_prev = 0.0, time.time()
    print("Webcam running. Press Q or ESC to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from camera.")
            break
        frame = cv2.flip(frame, 1)  # mirror for natural interaction

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(90, 90))

        if len(faces) > 0:
            # Classify the largest face
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            # Expand the box slightly, FER training crops include the full face
            pad = int(0.1 * w)
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(frame.shape[1], x + w + pad), min(frame.shape[0], y + h + pad)
            probs = clf.predict(frame[y0:y1, x0:x1])
            smoothed = probs if smoothed is None else SMOOTHING * smoothed + (1 - SMOOTHING) * probs

            top = int(np.argmax(smoothed))
            label = clf.labels[top]
            color = EMOTION_COLORS.get(label, (0, 255, 0))
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
            text = f"{label} {smoothed[top]:.0%}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(frame, (x0, y0 - th - 12), (x0 + tw + 10, y0), color, -1)
            cv2.putText(frame, text, (x0 + 5, y0 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        if smoothed is not None:
            draw_probability_bars(frame, clf.labels, smoothed)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        cv2.putText(frame, f"{fps:.0f} FPS", (frame.shape[1] - 110, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Emotion Recognition (ViT) - press Q to quit", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
