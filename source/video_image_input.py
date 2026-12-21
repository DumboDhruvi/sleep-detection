"""Helpers for loading saved video and image files for sleep detection."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - depends on environment
    cv2 = None

try:
    from source.sleep_detection import analyze_frames, detect_sleep
except ImportError:  # pragma: no cover - direct script execution from source/
    from sleep_detection import analyze_frames, detect_sleep


def load_video_frames(video_path: str):
    """Extract all frames from a video file."""
    if cv2 is None:
        raise RuntimeError(
            "OpenCV (`cv2`) is required to load video files. "
            "Install `opencv-python-headless` or `opencv-contrib-python`."
        )

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Error opening video file: {video_path}")

    frames = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
    finally:
        cap.release()
    return frames


def load_video(video_path: str) -> Optional[Tuple[bool, int]]:
    """Load a video file and return `(is_sleeping, human_status)` or `None` on failure."""
    try:
        frames = load_video_frames(video_path)
    except (FileNotFoundError, RuntimeError) as exc:
        print(str(exc))
        return None
    return detect_sleep(frames, mode="video")


def load_image(image_path: str) -> Optional[Tuple[bool, int]]:
    """Load an image file and return `(is_sleeping, human_status)` or `None` on failure."""
    if cv2 is None:
        print(
            "OpenCV (`cv2`) is required to load image files. "
            "Install `opencv-python-headless` or `opencv-contrib-python`."
        )
        return None

    path = Path(image_path)
    if not path.is_file():
        print(f"Image file not found: {image_path}")
        return None

    image = cv2.imread(str(path))
    if image is None:
        print(f"Error loading image file: {image_path}")
        return None

    return detect_sleep([image], mode="image")


def analyze_video_file(video_path: str, **kwargs):
    """Load a video file and return a rich `SleepAnalysisResult`."""
    frames = load_video_frames(video_path)
    return analyze_frames(frames, mode="video", **kwargs)


if __name__ == "__main__":
    sample_video = "test_cases/test_file_awake.mp4"
    sample_image = "test_cases/test_file_image_awake.jpg"
    print("Video result:", load_video(sample_video))
    print("Image result:", load_image(sample_image))
