"""Webcam capture utilities for real-time sleep detection."""

from __future__ import annotations

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - depends on environment
    cv2 = None


def get_camera_input(num_frames: int = 300, camera_index: int = 0) -> np.ndarray:
    """Capture frames from the default webcam.

    Raises RuntimeError if OpenCV or a camera device is unavailable.
    """
    if cv2 is None:
        raise RuntimeError(
            "OpenCV (`cv2`) is required for webcam capture. "
            "Install `opencv-contrib-python` to enable live camera input."
        )

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera device index {camera_index}.")

    frames = []
    try:
        while len(frames) < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
            cv2.imshow("Camera Feed", frame)
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return np.array(frames)
