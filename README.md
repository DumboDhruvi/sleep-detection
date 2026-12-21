# Sleep Detection System

[![CI](https://github.com/DumboDhruvi/sleep-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/DumboDhruvi/sleep-detection/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/DumboDhruvi/sleep-detection)](https://github.com/DumboDhruvi/sleep-detection/releases)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://dumbodhruvi.github.io/sleep-detection)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Cross-platform **sleep and drowsiness detection system** powered by **Eye Aspect Ratio (EAR)** analysis from 68-point facial landmarks. Supports live webcam/image/video inference (OpenCV + Dlib) as well as **100% offline demo mode** via an interactive Streamlit dashboard, CLI, and automated test suite.

---

## Features

- **EAR Drowsiness Detection**: Computes `EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)` across both eyes and requires consecutive closed-eye frames (`EYE_AR_CONSEC_FRAMES`) to avoid false alarms on normal blinks.
- **Interactive Streamlit Dashboard (`app.py`)**: Simulate awake, drowsy, blinking, and no-human sessions with live EAR waveform charts, tune thresholds via sidebar sliders, and run image inference when CV dependencies are installed.
- **Graceful Cross-Platform Fallback**: OpenCV (`cv2`) and Dlib (`dlib`) are lazily imported; pure-NumPy EAR math, histogram equalization, demo simulations, and tests run cleanly on headless Linux/macOS/CI without native builds.
- **Multiple Interfaces**: CLI (`source.main`), Streamlit dashboard (`app.py`), legacy Tkinter GUI (`start_app.py`), and reusable Python API (`source.sleep_detection`).
- **Backward-Compatible Tuple Contract**: `detect_sleep()` continues returning `(is_sleeping, human_status)` while `analyze_frames()` / `analyze_ear_sequence()` provide rich `SleepAnalysisResult` objects.

---

## Screenshots

| Awake | Sleeping |
| :---: | :---: |
| ![Awake detection](awake.png) | ![Sleeping detection](sleeping.png) |

---

## Installation

### Core + Interactive Dashboard (Offline-Ready)
```bash
git clone https://github.com/DumboDhruvi/sleep-detection.git
cd sleep-detection
pip install -e ".[ui]"
```

### Optional Live Computer Vision (Webcam / Image / Video)
```bash
pip install -e ".[cv]"
```
Download Dlib's 68-point facial landmark model from `http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2`, extract it, and place `shape_predictor_68_face_landmarks.dat` in the project root or `models/` (or set `SHAPE_PREDICTOR_PATH`).

---

## Usage

### Streamlit Dashboard
```bash
streamlit run app.py
```

### CLI (Demo & Live Webcam)
```bash
# Offline demo scenarios: awake, drowsy, blinking, no_human
python3 -m source.main --demo drowsy --frames 60

# Live webcam (requires OpenCV, Dlib, and shape predictor model)
python3 -m source.main --frames 50 --threshold 0.25 --consec-frames 10
```

### Legacy Tkinter GUI
```bash
python3 start_app.py
```

---

## Configuration

Copy `.env.example` to `.env` if you store the landmark model in a custom location:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SHAPE_PREDICTOR_PATH` | `shape_predictor_68_face_landmarks.dat` | Path to Dlib's extracted 68-point facial landmark predictor file. |

---

## Project Structure

```text
sleep-detection/
├── app.py                   # Interactive Streamlit dashboard (offline demo + upload)
├── start_app.py             # Legacy Tkinter GUI launcher
├── source/
│   ├── __init__.py          # Package exports & __version__
│   ├── sleep_detection.py   # EAR math, preprocessing, demo generator & detector
│   ├── camera_input.py      # Lazy-guarded webcam capture helper
│   ├── video_image_input.py # Saved video & image loaders
│   ├── main.py              # CLI entrypoint (--demo and live webcam)
│   └── gui.py               # Tkinter desktop interface
├── tests/
│   └── test_sleep_detection.py  # Offline unit & optional Streamlit AppTest suite
├── test_cases/              # Sample awake/sleeping images and videos
├── docs/index.html          # GitHub Pages landing page
├── .github/workflows/ci.yml # CI workflow (py_compile + pytest)
├── pyproject.toml           # Package metadata & optional dependency groups
├── requirements.txt         # Core dependencies
├── .env.example             # Optional environment variable template
├── CHANGELOG.md             # Release history
└── LICENSE                  # MIT License
```

---

## Testing

Run the offline test suite (no webcam, GPU, OpenCV, or Dlib required):
```bash
PYTHONPATH=. python3 -m unittest discover tests -v
```

---

## Contributors

- **Dhruv Kumar**
- **Akshint Varma**

## License

MIT License — see [LICENSE](LICENSE) for details.
