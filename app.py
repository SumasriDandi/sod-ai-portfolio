
from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import streamlit as st


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent
METRICS_DIR = ROOT / "outputs" / "metrics"

st.set_page_config(
    page_title="SOD AI | Geospatial Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# STYLING
# ==========================================

css_path = ROOT / "frontend" / "styles.css"

if css_path.is_file():
    st.html(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>"
    )


# ==========================================
# DATA LOADING
# ==========================================

@st.cache_data
def load_json(filename):

    path = METRICS_DIR / filename

    if path.is_file():
        return json.loads(
            path.read_text(encoding="utf-8")
        )

    return {}


@st.cache_data
def load_csv(filename):

    path = METRICS_DIR / filename

    if path.is_file():

        df = pd.read_csv(path)

        df.columns = df.columns.str.strip()

        return df

    return pd.DataFrame()


metrics = load_json("test_metrics.json")

per_class = load_csv("per_class_metrics.csv")

comparison = load_csv("model_comparison.csv")

training = load_csv("finetuned_results.csv")


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.html("""
        <div class="sidebar-brand">SOD AI</div>
        <div class="sidebar-subtitle">
            GEOSPATIAL OBJECT INTELLIGENCE
        </div>
    """)

    st.caption("WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Mission Control",
            "Object Detection",
            "Spatial Intelligence",
            "Model Performance",
            "Reports & Data"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("MODEL ARCHITECTURE")

    st.markdown("**YOLO11n-OBB**")

    st.caption("Oriented Object Detection")

    st.info("Portfolio mode")

    st.caption(
        "Recorded evaluation results. "
        "Live inference is not enabled."
    )

    st.divider()

    st.markdown("""
    **Object classes:** 4

    **Training tile size:** 640 × 640

    **Local inference:** CPU

    **GIS integration:** Implemented
    """)

    st.divider()

    st.caption("Developed by Sumasri Dandi")


# ==========================================
# PERFORMANCE METRICS
# ==========================================

def show_metrics():

    columns = st.columns(4)

    items = [
        ("mAP@50", "mAP50"),
        ("mAP@50–95", "mAP50-95"),
        ("Precision", "precision"),
        ("Recall", "recall")
    ]

    for column, (label, key) in zip(columns, items):

        value = metrics.get(key)

        formatted = (
            f"{value * 100:.2f}%"
            if isinstance(value, (int, float))
            else "Unavailable"
        )

        column.metric(label, formatted)

    st.caption(
        "Recorded results from the custom DOTA-v1.0 "
        "test subset; not an official DOTA benchmark."
    )


# ==========================================
# HOME
# ==========================================

if page == "Home":

    st.title("SOD AI")

    st.subheader(
        "Satellite Object Detection & Geospatial Intelligence"
    )

    st.write(
        "An end-to-end geospatial AI system for detecting "
        "oriented objects in high-resolution aerial imagery "
        "and converting predictions into GIS-ready outputs."
    )

    show_metrics()

    st.divider()

    st.subheader("System capabilities")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        ### Computer Vision

        - YOLO11n-OBB fine-tuning
        - Oriented bounding boxes
        - Sliding-window inference
        - Rotated duplicate suppression
        """)

    with col2:

        st.markdown("""
        ### Geospatial Engineering

        - GeoTIFF metadata analysis
        - Pixel-to-map transformations
        - Spatial attribute calculations
        - GeoJSON and GeoPackage exports
        """)

    st.info(
        "This public portfolio presents recorded results "
        "from the completed local AI system."
    )

    st.markdown(
        "[View GitHub project]"
        "(https://github.com/SumasriDandi/"
        "satellite-object-detection)"
    )


# ==========================================
# MISSION CONTROL
# ==========================================

elif page == "Mission Control":

    st.title("Mission Control")

    st.caption(
        "GEOSPATIAL INTELLIGENCE SYSTEM / OVERVIEW"
    )

    show_metrics()

    st.divider()

    st.subheader("Dataset overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Source images inspected", 469)

    c2.metric("Processed tiles", 1642)

    c3.metric("Test tiles", 447)

    split = pd.DataFrame({
        "Split": ["Training", "Validation", "Testing"],
        "Tiles": [648, 547, 447]
    })

    fig = px.bar(
        split,
        x="Split",
        y="Tiles",
        color_discrete_sequence=["#2CBFA0"],
        template="plotly_dark"
    )

    st.plotly_chart(fig)


# ==========================================
# OBJECT DETECTION
# ==========================================

elif page == "Object Detection":

    st.title("Object Detection")

    st.info(
        "Live object detection is available in the "
        "local application only."
    )

    st.subheader("Supported object classes")

    cols = st.columns(4)

    for col, name in zip(
        cols,
        [
            "Small vehicle",
            "Large vehicle",
            "Tennis court",
            "Swimming pool"
        ]
    ):
        col.markdown(f"**{name}**")

    st.divider()

    st.subheader("Inference architecture")

    st.code("""
RGB aerial image
        |
        v
Sliding-window tiling
        |
        v
YOLO11n-OBB inference
        |
        v
Coordinate reconstruction
        |
        v
Class-aware rotated NMS
        |
        v
Final detections
    """, language="text")

    st.subheader("Recorded duplicate suppression test")

    col1, col2, col3 = st.columns(3)

    col1.metric("Raw predictions", 64)

    col2.metric("Final predictions", 28)

    col3.metric("Duplicates suppressed", 36)

    st.caption(
        "Recorded results from one evaluated "
        "full-scene image."
    )


# ==========================================
# SPATIAL INTELLIGENCE
# ==========================================

elif page == "Spatial Intelligence":

    st.title("Spatial Intelligence")

    st.subheader("Geospatial processing workflow")

    st.markdown("""
    1. Read raster CRS and affine transform.
    2. Convert detection pixels to map coordinates.
    3. Generate valid oriented polygon geometries.
    4. Calculate area, perimeter and dimensions.
    5. Reproject coordinates when required.
    6. Export vector features and spatial statistics.
    """)

    st.divider()

    st.subheader("Interactive spatial measurement example")

    st.caption(
        "Synthetic rectangular example for demonstrating "
        "pixel-to-metre conversion, not a model prediction."
    )

    resolution = st.slider(
        "Ground resolution (metres per pixel)",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.1
    )

    width_pixels = st.number_input(
        "Rectangle width in pixels",
        min_value=1,
        max_value=1000,
        value=100
    )

    height_pixels = st.number_input(
        "Rectangle height in pixels",
        min_value=1,
        max_value=1000,
        value=50
    )

    width_m = width_pixels * resolution

    height_m = height_pixels * resolution

    area_m2 = width_m * height_m

    perimeter_m = 2 * (width_m + height_m)

    c1, c2, c3 = st.columns(3)

    c1.metric("Width", f"{width_m:.2f} m")

    c2.metric("Height", f"{height_m:.2f} m")

    c3.metric("Area", f"{area_m2:.2f} m²")

    st.metric("Perimeter", f"{perimeter_m:.2f} m")

    st.caption(
        "Assumes square pixels in a projected "
        "coordinate system with metre units."
    )


# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("Model Performance")

    show_metrics()

    st.divider()

    st.subheader("Baseline vs Fine-tuned")

    if not comparison.empty:

        st.dataframe(
            comparison,
            hide_index=True,
            width="stretch"
        )

        required = {
            "model",
            "mAP50",
            "mAP50-95"
        }

        if required.issubset(comparison.columns):

            fig = px.bar(
                comparison,
                x="model",
                y=["mAP50", "mAP50-95"],
                barmode="group",
                template="plotly_dark",
                color_discrete_sequence=[
                    "#2CBFA0",
                    "#4287F5"
                ]
            )

            st.plotly_chart(fig)

    st.divider()

    st.subheader("Fine-tuning history")

    if not training.empty:

        available = [
            column for column in [
                "metrics/mAP50(B)",
                "metrics/mAP50-95(B)"
            ]
            if column in training.columns
        ]

        if "epoch" in training.columns and available:

            fig = px.line(
                training,
                x="epoch",
                y=available,
                markers=True,
                template="plotly_dark"
            )

            st.plotly_chart(fig)

    st.divider()

    st.subheader("Per-class evaluation")

    if not per_class.empty:

        st.dataframe(
            per_class,
            hide_index=True,
            width="stretch"
        )

    st.caption(
        "Evaluation limitations: custom source-image "
        "split, filtered image tiles and possible "
        "DOTA pretraining overlap."
    )


# ==========================================
# REPORTS AND DATA
# ==========================================

elif page == "Reports & Data":

    st.title("Reports & Data")

    st.write(
        "Download numerical evaluation reports from "
        "the completed project."
    )

    if METRICS_DIR.is_dir():

        files = sorted(
            path for path in METRICS_DIR.iterdir()
            if path.suffix in [".csv", ".json"]
            and path.is_file()
        )

        for path in files:

            col1, col2 = st.columns([3, 1])

            with col1:

                st.write(
                    path.stem
                    .replace("_", " ")
                    .title()
                )

            with col2:

                st.download_button(
                    "Download",
                    data=path.read_bytes(),
                    file_name=path.name,
                    mime=(
                        "text/csv"
                        if path.suffix == ".csv"
                        else "application/json"
                    ),
                    key=path.name
                )

    else:

        st.warning("Evaluation reports unavailable.")

    st.info(
        "Raw imagery, annotations and trained model "
        "weights are not distributed through this portfolio."
    )


# ==========================================
# FOOTER
# ==========================================

st.html("""
    <div class="app-footer">
        SOD AI · GEOSPATIAL INTELLIGENCE SYSTEM
        · DEVELOPED BY SUMASRI DANDI
    </div>
""")
