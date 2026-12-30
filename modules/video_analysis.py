"""
video_analysis.py - optional video presence check using OpenCV's face detector.

Only a rough engagement proxy: is a face visible and how large is it in the frame (framing / camera distance)?
Audio-only uploads (wav, mp3, m4a ...) simply return an empty report.
"""

import os
from dataclasses import dataclass

AUDIO_ONLY = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".wma"}


@dataclass
class VideoReport:
    frames_sampled: int = 0
    frames_with_face: int = 0
    face_presence_ratio: float = 0.0
    avg_face_size_ratio: float = 0.0     # face area / frame area, averaged over frames with a face


def analyze_video(path: str, max_frames: int = 60) -> VideoReport:
    if os.path.splitext(path)[1].lower() in AUDIO_ONLY:
        return VideoReport()
    try:
        import cv2
        import numpy as np
    except ImportError:
        return VideoReport()

    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return VideoReport()
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return VideoReport()
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if cascade.empty():
            return VideoReport()

        sampled, with_face, sizes = 0, 0, []
        for idx in np.linspace(0, total - 1, min(max_frames, total)).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            sampled += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
            if len(faces):
                with_face += 1
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                sizes.append((w * h) / float(frame.shape[0] * frame.shape[1]))
        if sampled == 0:
            return VideoReport()
        return VideoReport(
            frames_sampled=sampled, frames_with_face=with_face,
            face_presence_ratio=round(with_face / sampled, 3),
            avg_face_size_ratio=round(float(np.mean(sizes)), 3) if sizes else 0.0,
        )
    finally:
        cap.release()
