"""Offline unit and integration tests for sleep-detection."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from source import (
    __version__,
    analyze_ear_sequence,
    analyze_frames,
    calculate_eye_aspect_ratio,
    detect_sleep,
    generate_demo_session,
    get_runtime_capabilities,
    preprocess_frame,
)
from source.main import format_status
from source.video_image_input import load_image, load_video


def _make_eye(open_height: float, width: float = 10.0, as_points: bool = False):
    """Create 6 synthetic eye landmarks yielding predictable EAR = open_height / width."""
    coords = [
        (0.0, 0.0),
        (width * 0.25, open_height / 2.0),
        (width * 0.75, open_height / 2.0),
        (width, 0.0),
        (width * 0.75, -open_height / 2.0),
        (width * 0.25, -open_height / 2.0),
    ]
    if as_points:
        return [SimpleNamespace(x=x, y=y) for x, y in coords]
    return coords


class _FakeShape:
    def __init__(self, eye_height: float):
        self._parts = [SimpleNamespace(x=0.0, y=0.0) for _ in range(68)]
        left = _make_eye(eye_height, as_points=True)
        right = _make_eye(eye_height, as_points=True)
        for i, pt in enumerate(left):
            self._parts[36 + i] = pt
        for i, pt in enumerate(right):
            self._parts[42 + i] = pt

    def parts(self):
        return self._parts


class TestSleepDetection(unittest.TestCase):
    def test_version_exported(self):
        self.assertEqual(__version__, "1.0.0")

    def test_ear_open_and_closed_tuple_and_dlib_points(self):
        open_ear_tuple = calculate_eye_aspect_ratio(_make_eye(3.5, width=10.0, as_points=False))
        open_ear_pts = calculate_eye_aspect_ratio(_make_eye(3.5, width=10.0, as_points=True))
        closed_ear = calculate_eye_aspect_ratio(_make_eye(1.2, width=10.0, as_points=True))
        self.assertAlmostEqual(open_ear_tuple, 0.35, places=4)
        self.assertAlmostEqual(open_ear_pts, 0.35, places=4)
        self.assertAlmostEqual(closed_ear, 0.12, places=4)

    def test_ear_zero_horizontal_distance_returns_zero(self):
        collapsed = [(5.0, 5.0)] * 6
        self.assertEqual(calculate_eye_aspect_ratio(collapsed), 0.0)

    def test_ear_invalid_landmark_count_raises(self):
        with self.assertRaises(ValueError):
            calculate_eye_aspect_ratio([(0, 0), (1, 1)])

    def test_preprocess_frame_rgb_and_empty(self):
        frame = np.random.randint(0, 255, size=(16, 16, 3), dtype=np.uint8)
        out = preprocess_frame(frame)
        self.assertEqual(out.shape, (16, 16, 3))
        self.assertEqual(out.dtype, np.uint8)

        with self.assertRaises(ValueError):
            preprocess_frame(np.array([]))

    def test_analyze_ear_sequence_statuses(self):
        awake = analyze_ear_sequence([0.32] * 20, threshold=0.25, consec_frames=10)
        self.assertFalse(awake.is_sleeping)
        self.assertTrue(awake.human_present)
        self.assertEqual(awake.to_tuple(), (False, 1))

        sleeping = analyze_ear_sequence([0.32] * 5 + [0.15] * 12, threshold=0.25, consec_frames=10)
        self.assertTrue(sleeping.is_sleeping)
        self.assertTrue(sleeping.human_present)
        self.assertEqual(sleeping.to_tuple(), (True, 1))

        no_human = analyze_ear_sequence([None] * 10, threshold=0.25, consec_frames=5)
        self.assertFalse(no_human.human_present)
        self.assertEqual(no_human.to_tuple(), (True, 0))

        empty = analyze_ear_sequence([], threshold=0.25, consec_frames=5)
        self.assertFalse(empty.human_present)
        self.assertEqual(empty.status_label, "No Human Present")

    def test_demo_sessions(self):
        self.assertEqual(generate_demo_session("awake").status_label, "Awake")
        self.assertEqual(generate_demo_session("drowsy").status_label, "Sleeping")
        self.assertEqual(generate_demo_session("blinking").status_label, "Awake")
        self.assertEqual(generate_demo_session("no_human").status_label, "No Human Present")

    def test_detect_sleep_with_mocked_cv_models(self):
        dummy_frames = [np.full((24, 24, 3), 120, dtype=np.uint8) for _ in range(12)]
        fake_detector = lambda frame: ["face"]  # noqa: E731
        closed_predictor = lambda frame, face: _FakeShape(eye_height=1.2)  # noqa: E731
        open_predictor = lambda frame, face: _FakeShape(eye_height=3.4)  # noqa: E731
        no_face_detector = lambda frame: []  # noqa: E731

        self.assertEqual(
            detect_sleep(dummy_frames, detector=fake_detector, predictor=closed_predictor, consec_frames=5),
            (True, 1),
        )
        self.assertEqual(
            detect_sleep(dummy_frames, detector=fake_detector, predictor=open_predictor, consec_frames=5),
            (False, 1),
        )
        self.assertEqual(
            detect_sleep(dummy_frames, detector=no_face_detector, predictor=open_predictor),
            (True, 0),
        )

        # Single image mode
        img_result = analyze_frames(
            [dummy_frames[0]], mode="image", detector=fake_detector, predictor=closed_predictor
        )
        self.assertTrue(img_result.is_sleeping)
        self.assertEqual(img_result.frames_analyzed, 1)

    def test_format_status_helper(self):
        self.assertEqual(format_status((True, 0)), "No person detected")
        self.assertEqual(format_status((True, 1)), "Person is sleeping")
        self.assertEqual(format_status((False, 1)), "Person is awake")

    def test_runtime_capabilities_structure(self):
        caps = get_runtime_capabilities()
        for key in (
            "opencv_available",
            "dlib_available",
            "predictor_path",
            "predictor_available",
            "live_cv_ready",
        ):
            self.assertIn(key, caps)

    def test_load_video_and_image_missing_files_return_none(self):
        with patch("builtins.print"):
            self.assertIsNone(load_video("nonexistent_video.mp4"))
            self.assertIsNone(load_image("nonexistent_image.jpg"))

    @unittest.skipUnless(importlib.util.find_spec("streamlit") is not None, "streamlit not installed")
    def test_streamlit_dashboard_smoke(self):
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path)).run(timeout=15)
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
