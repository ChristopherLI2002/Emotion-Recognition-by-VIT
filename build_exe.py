"""Build EmotionRecognition.exe with PyInstaller (bundles local CK+ weights)."""
import os
import shutil
import subprocess
import sys

import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "vit-emotion-ckplus-model")
HAAR = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
DIST = os.path.join(ROOT, "dist", "EmotionRecognition")
WORK = os.path.join(ROOT, "build", "EmotionRecognition_work")
SPEC = os.path.join(ROOT, "build", "EmotionRecognition_out")


def main():
    if not os.path.isfile(os.path.join(MODEL_DIR, "model.safetensors")):
        raise SystemExit(
            "Missing vit-emotion-ckplus-model/. Train first (python train_ckplus.py) or download from Hub:\n"
            "  huggingface-cli download ChristopherLi/vit-ckplus-emotion --local-dir vit-emotion-ckplus-model"
        )
    if not os.path.isfile(HAAR):
        raise SystemExit(f"Missing OpenCV Haar cascade: {HAAR}")

    for path in (os.path.join(ROOT, "build"), os.path.join(ROOT, "dist")):
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--name", "EmotionRecognition",
        "--onedir",
        "--console",
        "--distpath", os.path.join(ROOT, "dist"),
        "--workpath", WORK,
        "--specpath", SPEC,
        "--collect-binaries", "torch",
        "--collect-data", "torch",
        "--collect-data", "cv2",
        "--collect-data", "transformers",
        "--hidden-import", "transformers.models.vit",
        "--hidden-import", "transformers.models.vit.modeling_vit",
        "--hidden-import", "transformers.models.vit.configuration_vit",
        "--hidden-import", "transformers.models.vit.image_processing_vit",
        "--hidden-import", "sklearn.utils._cython_blas",
        "--exclude-module", "matplotlib",
        "--exclude-module", "tkinter",
        "--exclude-module", "IPython",
        "--exclude-module", "notebook",
        "--exclude-module", "pytest",
        "--add-data", f"{MODEL_DIR}{os.pathsep}vit-emotion-ckplus-model",
        "--add-data", f"{HAAR}{os.pathsep}.",
        os.path.join(ROOT, "webcam_app.py"),
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=ROOT)

    dest_model = os.path.join(DIST, "vit-emotion-ckplus-model")
    if os.path.isdir(dest_model):
        shutil.rmtree(dest_model)
    shutil.copytree(MODEL_DIR, dest_model)

    exe = os.path.join(DIST, "EmotionRecognition.exe")
    if not os.path.isfile(exe):
        raise SystemExit("Build finished but EmotionRecognition.exe was not found.")
    print(f"\nBuild complete:\n  {exe}", flush=True)
    print("Double-click EmotionRecognition.exe (keep the whole EmotionRecognition folder together).", flush=True)


if __name__ == "__main__":
    main()
