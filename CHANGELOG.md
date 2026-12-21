# Changelog

All notable changes to **sleep-detection** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-21

### Added
- Offline-ready **Streamlit Dashboard** (`app.py`) with interactive EAR waveform scenarios, configurable `EYE_AR_THRESH` and `EYE_AR_CONSEC_FRAMES` sliders, runtime capability status, and image upload support.
- Structured `SleepAnalysisResult` dataclass, `analyze_ear_sequence()`, `analyze_frames()`, `generate_demo_session()`, `resolve_predictor_path()`, and `get_runtime_capabilities()` in `source/sleep_detection.py`.
- Offline CLI `--demo` mode (`awake`, `drowsy`, `blinking`, `no_human`) in `source/main.py`.
- Comprehensive offline test suite (`tests/test_sleep_detection.py`) covering EAR calculation, preprocessing, sequence analysis, mocked frame detection, demo sessions, IO error guards, and optional Streamlit `AppTest` smoke test.
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) running `py_compile` and `pytest` on Python 3.10–3.12.
- `pyproject.toml`, `.env.example`, `CHANGELOG.md`, and GitHub Pages site (`docs/index.html`).

### Fixed
- Replaced hardcoded Windows predictor path and eager `cv2`/`dlib` imports in `source/sleep_detection.py` with lazy optional imports and `SHAPE_PREDICTOR_PATH` env var lookup.
- Added zero-width eye guard (`C == 0`) and support for tuple/dict/`.x/.y` landmark formats in `calculate_eye_aspect_ratio()`.
- Cleaned up `LICENSE` to plain-text SPDX MIT format so GitHub license detection works properly.
- Guarded optional OpenCV imports and missing file errors in `source/camera_input.py` and `source/video_image_input.py`.
- Rewrote `README.md` with badges, fixed code blocks, architecture overview, quickstart, and configuration docs.
