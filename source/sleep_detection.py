"""Core Eye Aspect Ratio (EAR) calculation and sleep detection logic.

OpenCV (`cv2`) and Dlib (`dlib`) are loaded lazily so that pure-NumPy EAR
analysis, demo simulations, unit tests, and the Streamlit dashboard work
gracefully on headless machines without native CV dependencies or model files.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - depends on environment
    cv2 = None

try:
    import dlib  # type: ignore
except ImportError:  # pragma: no cover - depends on environment
    dlib = None

# Default constants for EAR calculation
EYE_AR_THRESH = 0.25  # Threshold below which an eye is considered closed
EYE_AR_CONSEC_FRAMES = 10  # Consecutive closed-eye frames to confirm sleep

_DEFAULT_PREDICTOR_CANDIDATES = (
    "shape_predictor_68_face_landmarks.dat",
    "models/shape_predictor_68_face_landmarks.dat",
)

_CACHED_DETECTOR: Any = None
_CACHED_PREDICTOR: Any = None
_CACHED_PREDICTOR_PATH: Optional[str] = None


@dataclass
class SleepAnalysisResult:
    """Structured result returned by `analyze_frames` and `analyze_ear_sequence`."""

    is_sleeping: bool
    human_present: bool
    status_label: str
    ear_values: List[Optional[float]]
    avg_ear: Optional[float]
    min_ear: Optional[float]
    max_consecutive_closed: int
    frames_analyzed: int
    frames_with_face: int
    threshold: float
    consec_frames_required: int
    demo_mode: bool = False

    def to_tuple(self) -> Tuple[bool, int]:
        """Backward-compatible `(is_sleeping, human_status)` tuple contract."""
        if not self.human_present:
            return (True, 0)
        return (self.is_sleeping, 1)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_predictor_path(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Locate the Dlib 68-point facial landmark predictor file if available."""
    candidates: List[str] = []
    if explicit_path:
        candidates.append(explicit_path)
    env_path = os.environ.get("SHAPE_PREDICTOR_PATH")
    if env_path:
        candidates.append(env_path)
    candidates.extend(_DEFAULT_PREDICTOR_CANDIDATES)

    repo_root = Path(__file__).resolve().parent.parent
    for candidate in candidates:
        p = Path(candidate).expanduser()
        if p.is_file():
            return p
        rel = repo_root / candidate
        if rel.is_file():
            return rel
    return None


def get_runtime_capabilities(predictor_path: Optional[str] = None) -> Dict[str, Any]:
    """Report which optional computer-vision dependencies are available."""
    resolved = resolve_predictor_path(predictor_path)
    return {
        "opencv_available": cv2 is not None,
        "dlib_available": dlib is not None,
        "predictor_path": str(resolved) if resolved else None,
        "predictor_available": resolved is not None,
        "live_cv_ready": cv2 is not None and dlib is not None and resolved is not None,
    }


def _load_default_detector_and_predictor(
    predictor_path: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Lazily initialize Dlib's frontal face detector and landmark predictor."""
    global _CACHED_DETECTOR, _CACHED_PREDICTOR, _CACHED_PREDICTOR_PATH

    if dlib is None:
        raise RuntimeError(
            "Dlib is not installed. Install optional CV dependencies or use Demo Mode."
        )

    resolved = resolve_predictor_path(predictor_path)
    if resolved is None:
        raise FileNotFoundError(
            "Could not find 'shape_predictor_68_face_landmarks.dat'. "
            "Set SHAPE_PREDICTOR_PATH or place it in the project root / models/ directory."
        )

    if _CACHED_DETECTOR is None:
        _CACHED_DETECTOR = dlib.get_frontal_face_detector()

    resolved_str = str(resolved)
    if _CACHED_PREDICTOR is None or _CACHED_PREDICTOR_PATH != resolved_str:
        _CACHED_PREDICTOR = dlib.shape_predictor(resolved_str)
        _CACHED_PREDICTOR_PATH = resolved_str

    return _CACHED_DETECTOR, _CACHED_PREDICTOR


def _to_point_array(eye: Sequence[Any]) -> np.ndarray:
    """Convert 6 eye landmarks (dlib points, dicts, or (x, y) sequences) to float array."""
    if len(eye) != 6:
        raise ValueError(f"Expected exactly 6 eye landmarks, got {len(eye)}.")

    coords = []
    for p in eye:
        if hasattr(p, "x") and hasattr(p, "y"):
            coords.append([float(p.x), float(p.y)])
        elif isinstance(p, dict):
            coords.append([float(p["x"]), float(p["y"])])
        else:
            coords.append([float(p[0]), float(p[1])])
    return np.asarray(coords, dtype=float)


def calculate_eye_aspect_ratio(eye: Sequence[Any]) -> float:
    """Calculate the Eye Aspect Ratio (EAR) for a 6-point eye landmark sequence.

    Formula: EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    """
    eye_points = _to_point_array(eye)

    vertical_a = float(np.linalg.norm(eye_points[1] - eye_points[5]))
    vertical_b = float(np.linalg.norm(eye_points[2] - eye_points[4]))
    horizontal_c = float(np.linalg.norm(eye_points[0] - eye_points[3]))

    if horizontal_c == 0.0:
        return 0.0

    return (vertical_a + vertical_b) / (2.0 * horizontal_c)


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Convert frame to equalized grayscale BGR for more robust face detection."""
    if frame is None or frame.size == 0:
        raise ValueError("Cannot preprocess an empty frame.")

    if cv2 is not None:
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        equalized = cv2.equalizeHist(gray_frame)
        return cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)

    # Pure-NumPy fallback when OpenCV is unavailable (luminance + histogram equalization)
    if frame.ndim == 3:
        gray = np.dot(frame[..., :3].astype(float), [0.114, 0.587, 0.299])
        gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    else:
        gray_u8 = np.clip(frame, 0, 255).astype(np.uint8)

    hist = np.bincount(gray_u8.ravel(), minlength=256)
    cdf = hist.cumsum()
    cdf_masked = np.ma.masked_equal(cdf, 0)
    if cdf_masked.count() > 0 and cdf_masked.max() != cdf_masked.min():
        lut = (
            (cdf_masked - cdf_masked.min()) * 255 / (cdf_masked.max() - cdf_masked.min())
        ).filled(0).astype(np.uint8)
        eq = lut[gray_u8]
    else:
        eq = gray_u8
    return np.stack([eq, eq, eq], axis=-1)


def analyze_ear_sequence(
    ear_values: Sequence[Optional[float]],
    threshold: float = EYE_AR_THRESH,
    consec_frames: Optional[int] = None,
    mode: str = "video",
    demo_mode: bool = False,
) -> SleepAnalysisResult:
    """Analyze a per-frame sequence of EAR values (`None` means no face detected)."""
    required = 1 if mode == "image" else (
        EYE_AR_CONSEC_FRAMES if consec_frames is None else max(1, int(consec_frames))
    )
    values = [None if v is None else round(float(v), 4) for v in ear_values]
    total = len(values)
    valid_ears = [v for v in values if v is not None]
    frames_with_face = len(valid_ears)

    current_closed = 0
    max_closed = 0
    trailing_no_face = 0
    is_sleeping = False

    for val in values:
        if val is None:
            trailing_no_face += 1
            continue
        trailing_no_face = 0
        if val < threshold:
            current_closed += 1
            if current_closed > max_closed:
                max_closed = current_closed
            if current_closed >= required:
                is_sleeping = True
        else:
            current_closed = 0

    if total == 0:
        human_present = False
    elif mode == "image":
        human_present = frames_with_face > 0
    else:
        human_present = not (
            frames_with_face == 0 or trailing_no_face >= max(1, total // 2)
        )

    if not human_present:
        status_label = "No Human Present"
    elif is_sleeping:
        status_label = "Sleeping"
    else:
        status_label = "Awake"

    avg_ear = round(sum(valid_ears) / frames_with_face, 4) if frames_with_face else None
    min_ear = round(min(valid_ears), 4) if frames_with_face else None

    return SleepAnalysisResult(
        is_sleeping=bool(is_sleeping and human_present),
        human_present=human_present,
        status_label=status_label,
        ear_values=values,
        avg_ear=avg_ear,
        min_ear=min_ear,
        max_consecutive_closed=max_closed,
        frames_analyzed=total,
        frames_with_face=frames_with_face,
        threshold=float(threshold),
        consec_frames_required=required,
        demo_mode=demo_mode,
    )


def generate_demo_session(
    scenario: str = "drowsy",
    num_frames: int = 60,
    threshold: float = EYE_AR_THRESH,
    consec_frames: int = EYE_AR_CONSEC_FRAMES,
) -> SleepAnalysisResult:
    """Generate a deterministic simulated EAR session for offline demos and tests."""
    num_frames = max(1, int(num_frames))
    ear_values: List[Optional[float]] = []

    if scenario == "awake":
        for i in range(num_frames):
            ear_values.append(0.32 + 0.025 * math.sin(i / 4.0))
    elif scenario == "blinking":
        for i in range(num_frames):
            # Brief 3-frame blinks that should stay below EYE_AR_CONSEC_FRAMES
            if 10 <= i <= 12 or 30 <= i <= 32 or 48 <= i <= 50:
                ear_values.append(0.16)
            else:
                ear_values.append(0.31 + 0.015 * math.sin(i / 5.0))
    elif scenario == "no_human":
        ear_values = [None for _ in range(num_frames)]
    else:  # "drowsy" / falling asleep
        for i in range(num_frames):
            if i < num_frames // 3:
                ear_values.append(0.31 + 0.02 * math.sin(i / 3.0))
            elif i < (num_frames * 2) // 3:
                ear_values.append(0.19 - 0.02 * math.sin((i - num_frames // 3) / 4.0))
            else:
                ear_values.append(0.15 + 0.01 * math.cos(i / 3.0))

    return analyze_ear_sequence(
        ear_values=ear_values,
        threshold=threshold,
        consec_frames=consec_frames,
        mode="video",
        demo_mode=True,
    )


def analyze_frames(
    frames: Sequence[np.ndarray],
    mode: str = "video",
    threshold: float = EYE_AR_THRESH,
    consec_frames: Optional[int] = None,
    detector: Any = None,
    predictor: Any = None,
    predictor_path: Optional[str] = None,
) -> SleepAnalysisResult:
    """Run full frame-by-frame face detection and EAR sleep analysis."""
    if detector is None or predictor is None:
        default_det, default_pred = _load_default_detector_and_predictor(predictor_path)
        detector = detector if detector is not None else default_det
        predictor = predictor if predictor is not None else default_pred

    ear_values: List[Optional[float]] = []

    for frame in frames:
        if frame is None or getattr(frame, "size", 0) == 0:
            continue

        processed_frame = preprocess_frame(frame)
        faces = detector(processed_frame)
        if not faces:
            ear_values.append(None)
            continue

        # Evaluate the primary detected face (or minimum EAR across faces)
        face_ears: List[float] = []
        for face in faces:
            shape = predictor(processed_frame, face)
            landmarks = shape.parts()
            left_eye = [landmarks[i] for i in range(36, 42)]
            right_eye = [landmarks[i] for i in range(42, 48)]
            ear_left = calculate_eye_aspect_ratio(left_eye)
            ear_right = calculate_eye_aspect_ratio(right_eye)
            face_ears.append((ear_left + ear_right) / 2.0)

        ear_values.append(min(face_ears) if face_ears else None)

    return analyze_ear_sequence(
        ear_values=ear_values,
        threshold=threshold,
        consec_frames=consec_frames,
        mode=mode,
        demo_mode=False,
    )


def detect_sleep(
    frames: Sequence[np.ndarray],
    mode: str = "video",
    threshold: float = EYE_AR_THRESH,
    consec_frames: Optional[int] = None,
    detector: Any = None,
    predictor: Any = None,
    predictor_path: Optional[str] = None,
) -> Tuple[bool, int]:
    """Detect sleep from frames.

    Returns a backward-compatible `(is_sleeping, human_status)` tuple:
    - `(True, 0)`  -> no human present
    - `(True, 1)`  -> human present and sleeping
    - `(False, 1)` -> human present and awake
    """
    result = analyze_frames(
        frames=frames,
        mode=mode,
        threshold=threshold,
        consec_frames=consec_frames,
        detector=detector,
        predictor=predictor,
        predictor_path=predictor_path,
    )
    return result.to_tuple()
