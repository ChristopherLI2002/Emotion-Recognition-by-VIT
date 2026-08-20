"""Real-time emotion recognition from your webcam.

Detects faces with OpenCV and classifies each face with the fine-tuned ViT model.
An overlay shows the detected emotion and live probability bars.

Usage:
    python webcam_app.py
    python webcam_app.py --model ChristopherLi/vit-fer2013-emotion
    python webcam_app.py --camera 1
    EmotionRecognition.exe

Press Q or ESC to quit, or close the window.
"""
import argparse
import os
import sys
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
TRACK_IOU = 0.3
TRACK_MAX_MISSED = 8
HUB_DEFAULT = "ChristopherLi/vit-ckplus-emotion"
WINDOW_TITLE = "Emotion Recognition (ViT)"


def app_base_dir():
    """Folder that holds the .exe (frozen) or this script (dev)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def resource_dir():
    """PyInstaller unpack dir, or project root in development."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return app_base_dir()


def default_model_path():
    """Prefer a local bundled model so the .exe works offline."""
    candidates = [
        os.path.join(app_base_dir(), "vit-emotion-ckplus-model"),
        os.path.join(resource_dir(), "vit-emotion-ckplus-model"),
        "vit-emotion-ckplus-model",
    ]
    for path in candidates:
        if os.path.isfile(os.path.join(path, "config.json")):
            return path
    return HUB_DEFAULT


def haar_cascade_path():
    name = "haarcascade_frontalface_default.xml"
    bundled = os.path.join(resource_dir(), name)
    if os.path.isfile(bundled):
        return bundled
    return os.path.join(cv2.data.haarcascades, name)


def expand_box(x, y, w, h, frame_shape, pad_frac=0.1):
    pad = int(pad_frac * w)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(frame_shape[1], x + w + pad), min(frame_shape[0], y + h + pad)
    return x0, y0, x1, y1


def box_iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


class FaceTrack:
    def __init__(self, box, probs):
        self.box = box
        self.probs = probs
        self.missed = 0

    def area(self):
        x0, y0, x1, y1 = self.box
        return max(0, x1 - x0) * max(0, y1 - y0)


def match_tracks(tracks, detections):
    """Greedy IoU matching so each face keeps a stable smoothed probability."""
    unused_tracks = set(range(len(tracks)))
    unused_dets = set(range(len(detections)))
    pairs = []
    for ti, track in enumerate(tracks):
        for di, (box, _) in enumerate(detections):
            pairs.append((box_iou(track.box, box), ti, di))
    pairs.sort(reverse=True)
    matches = []
    for iou, ti, di in pairs:
        if iou < TRACK_IOU:
            break
        if ti in unused_tracks and di in unused_dets:
            matches.append((ti, di))
            unused_tracks.remove(ti)
            unused_dets.remove(di)
    return matches, unused_tracks, unused_dets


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

    def _to_tensor(self, face_bgr):
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        arr = gray.astype(np.float32) / 255.0
        arr = np.stack([arr] * 3, axis=0)
        arr = (arr - self.mean) / self.std
        return torch.from_numpy(arr)

    @torch.no_grad()
    def predict_many(self, faces_bgr):
        if not faces_bgr:
            return np.zeros((0, len(self.labels)), dtype=np.float32)
        batch = torch.stack([self._to_tensor(face) for face in faces_bgr]).to(self.device)
        if self.device == "cuda":
            batch = batch.half()
        logits = self.model(pixel_values=batch).logits
        return torch.softmax(logits.float(), dim=-1).cpu().numpy()


def draw_face(frame, box, labels, probs):
    x0, y0, x1, y1 = box
    top = int(np.argmax(probs))
    label = labels[top]
    color = EMOTION_COLORS.get(label, (0, 255, 0))
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
    text = f"{label} {probs[top]:.0%}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    ty = max(th + 12, y0)
    cv2.rectangle(frame, (x0, ty - th - 12), (x0 + tw + 10, ty), color, -1)
    cv2.putText(frame, text, (x0 + 5, ty - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)


def draw_probability_bars(frame, labels, probs, origin=(10, 10), width=190, title=None, compact=False):
    x0, y0 = origin
    row_h = 18 if compact else 24
    header = 20 if title else 0
    font = 0.38 if compact else 0.45
    panel_h = header + row_h * len(labels) + 12
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x0 - 6, y0 - 6),
        (x0 + width + 60, y0 + panel_h),
        (25, 25, 25),
        -1,
    )
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    if title:
        cv2.putText(frame, title, (x0, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, font, (220, 220, 220), 1)
    top = int(np.argmax(probs))
    for i, (name, p) in enumerate(zip(labels, probs)):
        y = y0 + header + i * row_h
        color = EMOTION_COLORS.get(name, (200, 200, 200))
        thickness = 2 if i == top else 1
        cv2.putText(frame, f"{name}", (x0, y + 14), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), thickness)
        bar_x = x0 + 80
        cv2.rectangle(frame, (bar_x, y + 4), (bar_x + width - 80, y + 16), (70, 70, 70), 1)
        cv2.rectangle(frame, (bar_x, y + 4), (bar_x + int((width - 80) * p), y + 16), color, -1)
        cv2.putText(frame, f"{p:.0%}", (bar_x + width - 72, y + 15), cv2.FONT_HERSHEY_SIMPLEX, font - 0.05, (255, 255, 255), 1)
    return panel_h


def draw_all_probability_bars(frame, labels, tracks):
    """One bar panel per visible face, stacked on the left."""
    visible = sorted([t for t in tracks if t.missed == 0], key=lambda t: t.area(), reverse=True)
    if not visible:
        return
    compact = len(visible) > 1
    y = 10
    for i, track in enumerate(visible, start=1):
        top_label = labels[int(np.argmax(track.probs))]
        if len(visible) == 1:
            title = f"Face 1: {top_label}"
        elif i == 1:
            title = f"Face {i}: {top_label}  ({len(visible)} faces)"
        else:
            title = f"Face {i}: {top_label}"
        h = draw_probability_bars(frame, labels, track.probs, origin=(10, y), compact=compact, title=title)
        y += h + 8


def main():
    parser = argparse.ArgumentParser(description="Real-time webcam emotion recognition")
    parser.add_argument(
        "--model",
        default=default_model_path(),
        help="local model dir or Hugging Face Hub id",
    )
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    args = parser.parse_args()

    print(f"Loading model from {args.model} ...")
    clf = EmotionClassifier(args.model)
    print(f"Running on {clf.device}. Classes: {clf.labels}")

    cascade = haar_cascade_path()
    detector = cv2.CascadeClassifier(cascade)
    if detector.empty():
        raise SystemExit(f"Failed to load face detector from: {cascade}")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}. Try --camera 1 (or check camera permissions).")

    tracks = []
    fps, t_prev = 0.0, time.time()
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    print("Webcam running. Press Q or ESC, or close the window, to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from camera.")
            break
        frame = cv2.flip(frame, 1)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60))

        crops, boxes = [], []
        for x, y, w, h in faces:
            x0, y0, x1, y1 = expand_box(x, y, w, h, frame.shape)
            if x1 - x0 < 20 or y1 - y0 < 20:
                continue
            boxes.append((x0, y0, x1, y1))
            crops.append(frame[y0:y1, x0:x1])

        detections = []
        if crops:
            all_probs = clf.predict_many(crops)
            detections = list(zip(boxes, all_probs))

        matches, unused_tracks, unused_dets = match_tracks(tracks, detections)
        for ti, di in matches:
            box, probs = detections[di]
            tracks[ti].box = box
            tracks[ti].probs = SMOOTHING * tracks[ti].probs + (1 - SMOOTHING) * probs
            tracks[ti].missed = 0
        for ti in unused_tracks:
            tracks[ti].missed += 1
        tracks = [t for t in tracks if t.missed <= TRACK_MAX_MISSED]
        for di in unused_dets:
            box, probs = detections[di]
            tracks.append(FaceTrack(box, probs))

        for track in tracks:
            if track.missed == 0:
                draw_face(frame, track.box, clf.labels, track.probs)

        draw_all_probability_bars(frame, clf.labels, tracks)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        cv2.putText(frame, f"{fps:.0f} FPS", (frame.shape[1] - 110, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow(WINDOW_TITLE, frame)
        key = cv2.waitKey(1) & 0xFF
        closed = cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1
        if closed or key in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nError: {exc}")
        if getattr(sys, "frozen", False):
            input("\nPress Enter to close...")
        raise SystemExit(1) from exc
