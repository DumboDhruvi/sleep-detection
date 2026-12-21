"""CLI entrypoint for real-time webcam sleep detection."""

from __future__ import annotations

import argparse
import time

try:
    from source.camera_input import get_camera_input
    from source.sleep_detection import (
        EYE_AR_CONSEC_FRAMES,
        EYE_AR_THRESH,
        detect_sleep,
        generate_demo_session,
        get_runtime_capabilities,
    )
except ImportError:  # pragma: no cover - direct script execution from source/
    from camera_input import get_camera_input
    from sleep_detection import (
        EYE_AR_CONSEC_FRAMES,
        EYE_AR_THRESH,
        detect_sleep,
        generate_demo_session,
        get_runtime_capabilities,
    )


def format_status(result_tuple) -> str:
    is_sleeping, human_status = result_tuple
    if human_status == 0:
        return "No person detected"
    if is_sleeping:
        return "Person is sleeping"
    return "Person is awake"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sleep Detection System using Eye Aspect Ratio (EAR)."
    )
    parser.add_argument(
        "--frames", type=int, default=50, help="Frames to analyze per cycle (default: 50)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=EYE_AR_THRESH,
        help=f"EAR threshold (default: {EYE_AR_THRESH})",
    )
    parser.add_argument(
        "--consec-frames",
        type=int,
        default=EYE_AR_CONSEC_FRAMES,
        help=f"Consecutive closed-eye frames to confirm sleep (default: {EYE_AR_CONSEC_FRAMES})",
    )
    parser.add_argument(
        "--demo",
        choices=["awake", "drowsy", "blinking", "no_human"],
        default=None,
        help="Run a single offline simulated demo scenario instead of live webcam input.",
    )
    args = parser.parse_args()

    if args.demo:
        result = generate_demo_session(
            scenario=args.demo,
            num_frames=args.frames,
            threshold=args.threshold,
            consec_frames=args.consec_frames,
        )
        print(
            f"[DEMO: {args.demo}] Status: {result.status_label} | "
            f"Avg EAR: {result.avg_ear} | Min EAR: {result.min_ear} | "
            f"Max Closed Run: {result.max_consecutive_closed} frames"
        )
        return

    caps = get_runtime_capabilities()
    if not caps["live_cv_ready"]:
        print(
            "Live webcam mode requires OpenCV, Dlib, and shape_predictor_68_face_landmarks.dat.\n"
            f"Detected capabilities: {caps}\n"
            "Tip: run with `--demo drowsy` or launch the dashboard with `streamlit run app.py`."
        )
        return

    print("Starting camera input. Press Ctrl+C to stop.")
    try:
        while True:
            frames = get_camera_input(args.frames)
            result = detect_sleep(
                frames,
                threshold=args.threshold,
                consec_frames=args.consec_frames,
            )
            print(format_status(result))
            time.sleep(1)
    except (KeyboardInterrupt, EOFError):
        print("\nStopping detection...")


if __name__ == "__main__":
    main()
