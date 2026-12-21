"""Sleep Detection System core module."""

__version__ = "1.0.0"

from source.sleep_detection import (
    EYE_AR_CONSEC_FRAMES,
    EYE_AR_THRESH,
    SleepAnalysisResult,
    analyze_ear_sequence,
    analyze_frames,
    calculate_eye_aspect_ratio,
    detect_sleep,
    generate_demo_session,
    get_runtime_capabilities,
    preprocess_frame,
)

__all__ = [
    "__version__",
    "EYE_AR_THRESH",
    "EYE_AR_CONSEC_FRAMES",
    "SleepAnalysisResult",
    "calculate_eye_aspect_ratio",
    "preprocess_frame",
    "analyze_ear_sequence",
    "generate_demo_session",
    "analyze_frames",
    "detect_sleep",
    "get_runtime_capabilities",
]
