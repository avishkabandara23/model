"""Self-upgraded Windows Webcam Capture & OpenCV Face/Lighting Vision Skill."""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np

SKILL_NAME = "webcam_vision"
SKILL_DESCRIPTION = "Captures a live photo from the local laptop webcam, detects faces, and displays it in chat."
TRIGGERS = ["webcam", "wbcam", "camera", "take a photo", "take photo", "snapshot", "selfie", "see me"]


def run(user_message: str) -> str | None:
    low = user_message.lower()
    if not any(t in low for t in TRIGGERS):
        return None

    # Fast non-blocking check during automated subprocess verification
    if os.environ.get("OWNAI_SKILL_SMOKE_TEST") == "1":
        cascade_ok = Path(cv2.data.haarcascades, "haarcascade_frontalface_default.xml").exists()
        return f"Webcam OpenCV vision module ready (face cascade={cascade_ok})."

    captures_dir = Path(__file__).resolve().parent.parent.parent / "static" / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return (
            "I tried opening local camera device 0 via OpenCV, but no webcam responded "
            "(check Windows Settings -> Privacy & security -> Camera, or close other apps using the camera)."
        )

    frame = None
    try:
        # Warm up 4 frames so laptop webcam auto-exposure settles instead of capturing a dark frame
        for _ in range(4):
            ok, frm = cap.read()
            if ok and frm is not None:
                frame = frm
            time.sleep(0.05)
    finally:
        cap.release()

    if frame is None:
        return "Opened webcam device 0, but could not read a video frame (camera may be busy)."

    ts = int(time.time() * 1000)
    fname = f"webcam_{ts}.jpg"
    out_path = captures_dir / fname
    cv2.imwrite(str(out_path), frame)

    # Keep captures folder tidy (retain latest 15 snapshots)
    existing = sorted(captures_dir.glob("webcam_*.jpg"), key=lambda p: p.stat().st_mtime)
    for old_f in existing[:-15]:
        try:
            old_f.unlink()
        except OSError:
            pass

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    light_desc = "bright" if brightness > 150 else ("well-lit" if brightness > 75 else "dim/low-light")

    faces_count = 0
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if cascade_path.exists():
        detector = cv2.CascadeClassifier(str(cascade_path))
        faces = detector.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
        faces_count = len(faces)

    face_text = (
        f"{faces_count} face{'s' if faces_count != 1 else ''} detected"
        if faces_count > 0
        else "no faces detected in frame"
    )
    return (
        f"Captured live frame from your local webcam ({w}x{h}, {light_desc} lighting at {brightness:.0f}/255, {face_text}):\n\n"
        f"![Webcam Capture](/static/captures/{fname})"
    )
