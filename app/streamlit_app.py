
import threading
import time
from pathlib import Path
from string import ascii_uppercase

import av
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from streamlit_option_menu import option_menu
from streamlit_webrtc import webrtc_streamer
from ultralytics import YOLO


st.set_page_config(
    page_title="SignVision",
    page_icon=":material/sign_language:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# sign-language/app/streamlit_app.py -> sign-language/
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "runs" / "sign_language_yolo11n" / "weights" / "best.pt"

ACCENT = "#E8A33D"
TEXT = "#EDEBE6"
MUTED = "#9C998F"
LINE = "#2E2D29"

st.markdown(
    f"""
    <style>
    .block-container {{ max-width: 1080px; padding-top: 4rem; }}
    .brand {{ font-size: 1.25rem; font-weight: 600; }}
    .muted {{ color: {MUTED}; }}
    .stats {{
        display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
        border-top: 1px solid {LINE}; border-bottom: 1px solid {LINE};
        margin: 1.5rem 0 2.5rem;
    }}
    .stats div {{ padding: 1rem 0; }}
    .stats span {{ display: block; color: {MUTED}; font-size: .85rem; }}
    .stats strong {{ font-size: 1.5rem; font-weight: 500; }}
    .letters {{
        display: grid; grid-template-columns: repeat(auto-fill, minmax(56px, 1fr));
        gap: 6px; margin-bottom: 1rem;
    }}
    .letters div {{
        aspect-ratio: 1; display: flex; align-items: center; justify-content: center;
        border: 1px solid {LINE}; border-radius: 6px; font-size: 1.15rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def page_header(title, subtitle):
    st.title(title)
    st.markdown(f'<p class="muted">{subtitle}</p>', unsafe_allow_html=True)


@st.cache_resource
def load_model():
    # One model is shared by all sessions, so guard it with a lock
    return YOLO(MODEL_PATH), threading.Lock()


def detect(image, confidence):
    with lock:
        return model.predict(
            source=image,
            conf=confidence,
            imgsz=640,
            verbose=False
        )[0]


if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

model, lock = load_model()


# ---------- Sidebar ----------

with st.sidebar:
    st.markdown(
        '<div class="brand">SignVision</div>'
        '<div class="muted">ASL alphabet recognition</div>',
        unsafe_allow_html=True,
    )
    st.write("")

    page = option_menu(
        menu_title=None,
        options=["Dashboard", "Image Analysis", "Live Detection", "About"],
        icons=["house", "image", "camera-video", "info-circle"],
        default_index=0,
        styles={
            "container": {"padding": "0", "background-color": "transparent"},
            "icon": {"font-size": "15px", "color": "inherit"},
            "nav-link": {
                "font-family": "'IBM Plex Sans', sans-serif",
                "font-size": "15px",
                "color": TEXT,
                "margin": "2px 0",
                "padding": "10px 12px",
                "border-radius": "6px",
                "--hover-color": "#262522",
            },
            "nav-link-selected": {
                "background-color": ACCENT,
                "color": "#121211",
                "font-weight": "600",
            },
        },
    )

    st.divider()
    st.caption("Model: best.pt loaded")


# ---------- Dashboard ----------

if page == "Dashboard":
    page_header(
        "Sign language, letter by letter",
        "Detect American Sign Language hand signs from a photo or your camera.",
    )

    st.markdown(
        """
        <div class="stats">
            <div><span>Classes</span><strong>26</strong></div>
            <div><span>Architecture</span><strong>YOLO11</strong></div>
            <div><span>Inputs</span><strong>Image, Camera</strong></div>
            <div><span>Model</span><strong>Connected</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Alphabet")
    cells = "".join(
        f"<div>{c}</div>"
        for c in ascii_uppercase
    )
    st.markdown(f'<div class="letters">{cells}</div>', unsafe_allow_html=True)


# ---------- Image Analysis ----------

elif page == "Image Analysis":
    page_header("Image Analysis", "Upload a clear photo of one hand sign.")

    left, right = st.columns([1.2, 0.8], gap="large")

    with left:
        uploaded_file = st.file_uploader("Image", type=["jpg", "jpeg", "png"])
        preview = st.empty()

    with right:
        confidence = st.slider("Minimum confidence", 0.05, 0.95, 0.40, 0.05)

    if uploaded_file:
        image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
        image = np.asarray(image)[:, :, ::-1].copy()

        start = time.perf_counter()
        result = detect(image, confidence)
        elapsed = (time.perf_counter() - start) * 1000

        preview.image(result.plot(), channels="BGR", width="stretch")

        with right:
            if len(result.boxes):
                best = max(result.boxes, key=lambda box: float(box.conf))
                with st.container(border=True):
                    first, second = st.columns(2)
                    first.metric("Sign", result.names[int(best.cls)])
                    second.metric("Confidence", f"{float(best.conf):.0%}")
                st.caption(f"Processed in {elapsed:.0f} ms")
            else:
                st.info("No sign detected. Try a clearer photo or lower the minimum.")


# ---------- Live Detection ----------

elif page == "Live Detection":
    page_header("Live Detection", "Press Start and show a sign to the camera.")

    confidence = st.slider("Minimum confidence", 0.05, 0.95, 0.40, 0.05)

    def process_frame(frame):
        image = frame.to_ndarray(format="bgr24")
        result = detect(image, confidence)
        return av.VideoFrame.from_ndarray(result.plot(), format="bgr24")

    webrtc_streamer(
        key="live",
        video_frame_callback=process_frame,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )


# ---------- About ----------

elif page == "About":
    page_header(
        "About",
        "A computer vision project for recognizing ASL alphabet signs.",
    )

    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Scope")
        st.markdown(
            "- ASL alphabet recognition\n"
            "- Detection from images\n"
            "- Detection from the camera\n"
            "- Clear presentation of results"
        )

    with right:
        st.subheader("Built with")
        st.markdown(
            "- Python and OpenCV\n"
            "- YOLO11\n"
            "- Streamlit\n"
            "- streamlit-option-menu and streamlit-webrtc"
        )

    with st.expander("Development stage"):
        st.write(
            "Model training and evaluation are complete, "
            "and the trained model is connected to the interface."
        )


st.divider()
st.caption("SignVision · Sign Language Recognition Project")
