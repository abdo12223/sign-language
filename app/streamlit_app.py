import time
from string import ascii_uppercase
from pathlib import Path
import sys

import av
import streamlit as st
from PIL import Image
from streamlit_option_menu import option_menu
from streamlit_webrtc import webrtc_streamer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import InferencePipeline


st.set_page_config(
    page_title="SignVision",
    page_icon=":material/sign_language:",
    layout="wide",
    initial_sidebar_state="expanded",
)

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
def load_pipeline():
    return InferencePipeline()


try:
    pipeline = load_pipeline()
except (FileNotFoundError, ValueError, RuntimeError) as error:
    st.error(f"Could not initialize the inference pipeline: {error}")
    st.stop()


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
    cells = "".join(f"<div>{letter}</div>" for letter in ascii_uppercase)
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

    compare_settings = st.checkbox(
        "Compare inference settings (416, 640, 640 + TTA)",
        help="Runs the same uploaded image through all three settings for comparison.",
    )

    if uploaded_file:
        try:
            image = Image.open(uploaded_file)

            if compare_settings:
                comparisons = [
                    ("416 (current)", 416, False),
                    ("640", 640, False),
                    ("640 + TTA", 640, True),
                ]
                outputs = [
                    (
                        label,
                        pipeline.run(
                            image,
                            confidence=confidence,
                            image_size=image_size,
                            augment=augment,
                        ),
                    )
                    for label, image_size, augment in comparisons
                ]

                columns = st.columns(3)
                for column, (label, output) in zip(columns, outputs):
                    with column:
                        st.subheader(label)
                        st.image(
                            output.annotated_image,
                            channels="BGR",
                            width="stretch",
                        )
                        best = output.primary_detection
                        if best is not None:
                            st.metric("Predicted sign", best.label)
                            st.metric("Confidence", f"{best.confidence:.0%}")
                        else:
                            st.warning("No sign detected")
                        st.caption(
                            f"{output.inference_time_ms:.0f} ms · "
                            f"{len(output.detections)} detection(s)"
                        )
            else:
                output = pipeline.run(image, confidence=confidence)
                preview.image(
                    output.annotated_image,
                    channels="BGR",
                    width="stretch",
                )

                with right:
                    best = output.primary_detection
                    if best is not None:
                        with st.container(border=True):
                            first, second = st.columns(2)
                            first.metric("Sign", best.label)
                            second.metric("Confidence", f"{best.confidence:.0%}")
                        st.caption(f"Processed in {output.inference_time_ms:.0f} ms")
                        st.caption(f"Detections: {len(output.detections)}")
                    else:
                        st.info(
                            "No sign detected. Try a clearer photo or lower the minimum."
                        )
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            st.error(f"Could not process this image: {error}")


# ---------- Live Detection ----------

elif page == "Live Detection":
    page_header("Live Detection", "Press Start and show a sign to the camera.")

    confidence = st.slider("Minimum confidence", 0.05, 0.95, 0.40, 0.05)

    def process_frame(frame):
        image_bgr = frame.to_ndarray(format="bgr24")
        output = pipeline.run(
            image_bgr,
            input_format="BGR",
            confidence=confidence,
        )
        return av.VideoFrame.from_ndarray(
            output.annotated_image,
            format="bgr24",
        )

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
