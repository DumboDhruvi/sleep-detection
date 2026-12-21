"""Streamlit Dashboard for Sleep Detection System (EAR-based drowsiness monitoring)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import streamlit as st

from source.sleep_detection import (
    EYE_AR_CONSEC_FRAMES,
    EYE_AR_THRESH,
    analyze_frames,
    generate_demo_session,
    get_runtime_capabilities,
)

REPO_ROOT = Path(__file__).resolve().parent


def render_metrics(result) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Status", result.status_label)
    col2.metric("Avg EAR", f"{result.avg_ear:.3f}" if result.avg_ear is not None else "N/A")
    col3.metric("Min EAR", f"{result.min_ear:.3f}" if result.min_ear is not None else "N/A")
    col4.metric("Max Closed Frames", f"{result.max_consecutive_closed} / {result.consec_frames_required}")


def main() -> None:
    st.set_page_config(
        page_title="Sleep Detection Dashboard",
        page_icon="😴",
        layout="wide",
    )

    st.title("Sleep Detection System")
    st.caption(
        "Real-time & offline Eye Aspect Ratio (EAR) drowsiness monitoring powered by OpenCV, Dlib, and NumPy."
    )

    caps = get_runtime_capabilities()

    with st.sidebar:
        st.header("Detection Parameters")
        threshold = st.slider(
            "EAR Threshold (`EYE_AR_THRESH`)",
            min_value=0.10,
            max_value=0.40,
            value=EYE_AR_THRESH,
            step=0.01,
        )
        consec_frames = st.slider(
            "Consecutive Closed Frames",
            min_value=1,
            max_value=30,
            value=EYE_AR_CONSEC_FRAMES,
            step=1,
        )
        st.divider()
        st.subheader("Runtime Capabilities")
        st.write(f"- OpenCV: {'✅' if caps['opencv_available'] else '⚠️ Not installed'}")
        st.write(f"- Dlib: {'✅' if caps['dlib_available'] else '⚠️ Not installed'}")
        st.write(f"- 68-pt Landmark Model: {'✅' if caps['predictor_available'] else '⚠️ Missing'}")
        if not caps["live_cv_ready"]:
            st.info("Running in **Demo / Offline Mode**. All EAR analytics work without native CV libraries.")

    tab_demo, tab_upload, tab_about = st.tabs(
        ["Interactive Demo", "Image Analysis", "How It Works"]
    )

    with tab_demo:
        st.subheader("Simulated EAR Session Explorer")
        scenario_map = {
            "Falling Asleep (Drowsy)": "drowsy",
            "Alert / Awake": "awake",
            "Brief Blinks (Not Sleeping)": "blinking",
            "No Face Detected": "no_human",
        }
        selected_label = st.selectbox("Choose a scenario", list(scenario_map.keys()))
        num_frames = st.slider("Frames to simulate", min_value=20, max_value=120, value=60, step=10)

        result = generate_demo_session(
            scenario=scenario_map[selected_label],
            num_frames=num_frames,
            threshold=threshold,
            consec_frames=consec_frames,
        )
        render_metrics(result)

        if result.status_label == "Sleeping":
            st.error("Drowsiness confirmed: eyes remained below the EAR threshold.")
        elif result.status_label == "No Human Present":
            st.warning("No face detected in the majority of frames.")
        else:
            st.success("Subject appears awake and alert.")

        chart_data = {
            "EAR": [v if v is not None else np.nan for v in result.ear_values],
            "Threshold": [threshold] * len(result.ear_values),
        }
        st.line_chart(chart_data)

    with tab_upload:
        st.subheader("Upload an Image for Analysis")
        uploaded = st.file_uploader("Select a JPG or PNG image", type=["jpg", "jpeg", "png"])

        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Uploaded image", width=400)
            if caps["live_cv_ready"]:
                frame_rgb = np.asarray(image)
                frame_bgr = frame_rgb[:, :, ::-1]
                analysis = analyze_frames(
                    [frame_bgr],
                    mode="image",
                    threshold=threshold,
                    consec_frames=1,
                )
                render_metrics(analysis)
            else:
                st.warning(
                    "Live face/landmark inference requires OpenCV, Dlib, and "
                    "`shape_predictor_68_face_landmarks.dat`. Install optional CV dependencies "
                    "and set `SHAPE_PREDICTOR_PATH` to enable real image inference."
                )

        st.divider()
        st.subheader("Example Outputs")
        img_col1, img_col2 = st.columns(2)
        awake_img = REPO_ROOT / "awake.png"
        sleep_img = REPO_ROOT / "sleeping.png"
        if awake_img.is_file():
            img_col1.image(str(awake_img), caption="Awake Detection Example")
        if sleep_img.is_file():
            img_col2.image(str(sleep_img), caption="Sleeping Detection Example")

    with tab_about:
        st.subheader("Eye Aspect Ratio (EAR) Formula")
        st.latex(r"\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}")
        st.markdown(
            """
            1. **Face Detection**: Dlib's frontal face detector locates the subject's face.
            2. **Landmark Prediction**: A 68-point facial landmark model extracts eye contours (points 36–41 and 42–47).
            3. **EAR Calculation**: Vertical eyelid distances are divided by twice the horizontal eye width.
            4. **Sleep Confirmation**: Sleep is triggered only when EAR stays below `EYE_AR_THRESH` for
               at least `EYE_AR_CONSEC_FRAMES` consecutive frames (preventing false alarms on normal blinks).
            """
        )


if __name__ == "__main__":
    main()
