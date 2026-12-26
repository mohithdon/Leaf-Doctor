"""Leaf Doctor - Plant disease detection dashboard.
Run with: python -m streamlit run app.py
"""
import json
import os

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Leaf Doctor | Plant Health",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual design ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    /* Force a consistent LIGHT theme in the main app area */
    html, body, [data-testid="stAppViewContainer"], .stApp,
    [data-testid="stMain"], [data-testid="stMainBlockContainer"] {
        background: #f4f8f2 !important;
        color: #26352d !important;
        font-family: 'DM Sans', sans-serif !important;
    }
    [data-testid="stHeader"] {
        background: #f4f8f2 !important;
    }
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Main content text: dark, readable */
    [data-testid="stMain"] p,
    [data-testid="stMain"] label,
    [data-testid="stMain"] span,
    [data-testid="stMain"] small,
    [data-testid="stMain"] li,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] {
        color: #26352d;
    }
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4 {
        color: #173d2b !important;
        font-family: 'Manrope', sans-serif !important;
    }

    /* Hero banner */
    .hero {
        background: linear-gradient(120deg, #123d2a 0%, #216344 58%, #4b8a55 100%);
        padding: 2rem 2.2rem;
        border-radius: 22px;
        color: #ffffff !important;
        margin-bottom: 1.35rem;
        box-shadow: 0 12px 30px rgba(22,70,44,.14);
    }
    .hero h1 {
        color: #ffffff !important;
        font-size: 2.25rem;
        margin: 0 0 .35rem 0;
    }
    .hero p {
        color: #f0f7f1 !important;
        font-size: 1rem;
        margin: 0;
    }
    .eyebrow {
        color: #d8f0dd !important;
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin-bottom: .45rem;
    }

    .section-note {
        color: #587263 !important;
        margin-top: -.45rem;
        margin-bottom: 1.2rem;
    }

    /* Cards */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e1ebe1;
        border-radius: 16px;
        padding: 1rem 1.1rem;
        box-shadow: 0 4px 14px rgba(24,64,39,.045);
    }
    .metric-label {
        color: #557261 !important;
        font-size: .78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: .06em;
    }
    .metric-value {
        color: #17452e !important;
        font-family: 'Manrope', sans-serif;
        font-size: 1.25rem;
        font-weight: 800;
        margin-top: .25rem;
    }
    .result-card {
        background: #e7f3e8;
        border: 1px solid #c8e1cc;
        border-radius: 16px;
        padding: 1.1rem 1.25rem;
        margin: .7rem 0 1rem 0;
    }
    .result-label {
        color: #356847 !important;
        font-size: .78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: .07em;
    }
    .result-name {
        color: #17452e !important;
        font-family: 'Manrope', sans-serif;
        font-size: 1.35rem;
        font-weight: 800;
        margin-top: .25rem;
    }

    /* Tabs */
    [data-testid="stTabs"] button {
        color: #254b36 !important;
        font-weight: 700 !important;
    }
    [data-testid="stTabs"] button[aria-selected="true"] {
        color: #b33f50 !important;
    }

    /* Upload area and form controls */
    [data-testid="stFileUploader"] {
        background: #ffffff !important;
        border: 1px dashed #a8c6ad !important;
        border-radius: 14px !important;
        padding: .55rem !important;
    }
    [data-testid="stFileUploader"] * {
        color: #26352d !important;
    }
    [data-testid="stMain"] input,
    [data-testid="stMain"] textarea,
    [data-testid="stMain"] [data-baseweb="select"] > div {
        background: #ffffff !important;
        color: #26352d !important;
    }
    [data-testid="stMain"] button[kind="secondary"] {
        color: #214d35 !important;
        border-color: #9bbba2 !important;
        background: #ffffff !important;
    }

    /* Sidebar intentionally stays dark, with white readable text */
    [data-testid="stSidebar"] {
        background: #202820 !important;
    }
    [data-testid="stSidebar"] * {
        color: #f2f6f1;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #f2f6f1 !important;
    }

    .footer {
        color: #64796b !important;
        font-size: .8rem;
        text-align: center;
        padding-top: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Load model ----------
MODEL_PATH = "leaf_model.keras"
CLASSES_PATH = "classes.json"

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">AI-powered plant health assistant</div>
      <h1>🌿 Leaf Doctor</h1>
      <p>Identify possible plant leaf diseases, explore model insights, and review predictions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASSES_PATH):
    st.error("Model files are missing. Keep leaf_model.keras and classes.json beside app.py.")
    st.stop()


@st.cache_resource
def get_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH, "r", encoding="utf-8") as file:
        classes = json.load(file)
    return model, classes


model, classes = get_model()


def nice(class_name):
    return class_name.replace("___", ": ").replace("_", " ")


def prepare(uploaded_file):
    image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    array = np.asarray(image.resize((224, 224)), dtype="float32")[None, ...]
    return image, array


def gradcam(x, class_index):
    """Create a Grad-CAM heatmap for the selected prediction."""
    base = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
    with tf.GradientTape() as tape:
        features = base(model.get_layer("rescale")(x), training=False)
        tape.watch(features)
        score = model.get_layer("head")(model.get_layer("pool")(features))[:, class_index]
    gradients = tape.gradient(score, features)
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0].numpy()
    return cam / (cam.max() + 1e-8)


def metric_card(label, value):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.markdown("## 🌱 Controls")
    confidence_threshold = st.slider(
        "Low-confidence warning threshold", 0.0, 1.0, 0.70, 0.05
    )
    st.caption("Predictions below this confidence level will be flagged.")
    st.divider()
    st.markdown("### About this model")
    st.caption("MobileNetV2-based image classifier trained on the PlantVillage dataset.")
    st.caption("Use clear, close-up leaf images for the best chance of a useful prediction.")

history = st.session_state.setdefault("history", {})
diagnose_tab, batch_tab, history_tab, performance_tab = st.tabs(
    ["🔍 Diagnose", "📚 Batch analysis", "🕘 History", "📊 Model performance"]
)

# ---------- Single image diagnosis ----------
with diagnose_tab:
    st.subheader("Diagnose a leaf")
    st.markdown(
        '<p class="section-note">Upload a leaf image or use your camera.</p>',
        unsafe_allow_html=True,
    )
    source = st.radio(
        "Choose image source", ["Upload image", "Use camera"], horizontal=True
    )
    uploaded = (
        st.file_uploader(
            "Choose a leaf photo",
            type=["jpg", "jpeg", "png"],
            key="single_upload",
        )
        if source == "Upload image"
        else st.camera_input("Take a leaf photo", key="single_camera")
    )

    if uploaded is not None:
        image, x = prepare(uploaded)
        probabilities = model.predict(x, verbose=0)[0]
        top_indices = probabilities.argsort()[::-1][:3]
        best_index = int(top_indices[0])
        best_confidence = float(probabilities[best_index])
        history[uploaded.name] = {
            "file": uploaded.name,
            "prediction": nice(classes[best_index]),
            "confidence": round(best_confidence, 3),
        }

        st.markdown("---")
        left, right = st.columns([1, 1], gap="large")
        with left:
            st.image(image, caption="Uploaded leaf image", use_container_width=True)
        with right:
            heatmap = matplotlib.colormaps["jet"](gradcam(x, best_index))[..., :3]
            heat_image = Image.fromarray(np.uint8(heatmap * 255)).resize(image.size)
            overlay = Image.blend(image, heat_image, 0.40)
            st.image(
                overlay,
                caption="Grad-CAM: regions influencing the prediction",
                use_container_width=True,
            )

        st.markdown(
            f'<div class="result-card"><div class="result-label">Top prediction</div>'
            f'<div class="result-name">{nice(classes[best_index])}</div></div>',
            unsafe_allow_html=True,
        )
        m1, m2 = st.columns(2)
        with m1:
            metric_card("Model confidence", f"{best_confidence:.1%}")
        with m2:
            metric_card("Classes evaluated", str(len(classes)))

        if best_confidence < confidence_threshold:
            st.warning(
                "Low confidence. Try a clearer, well-lit leaf photo and seek local agricultural advice."
            )
        st.markdown("#### Top 3 predictions")
        for index in top_indices:
            st.progress(
                float(probabilities[index]),
                text=f"{nice(classes[index])} — {probabilities[index]:.1%}",
            )

        st.info(
            "This is an AI prediction, not a confirmed diagnosis. The model only recognizes its 38 trained classes. "
            "PlantVillage images were collected in controlled conditions, so performance on field photographs may differ."
        )
    else:
        st.info("Upload a clear leaf photo to begin diagnosis.")

# ---------- Batch predictions ----------
with batch_tab:
    st.subheader("Batch analysis")
    st.markdown(
        '<p class="section-note">Upload multiple leaf photos and compare their predictions.</p>',
        unsafe_allow_html=True,
    )
    files = st.file_uploader(
        "Choose multiple leaf photos",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_upload",
    )
    if files:
        rows = []
        progress = st.progress(0, text="Analysing images...")
        for number, file in enumerate(files, start=1):
            _, image_array = prepare(file)
            probabilities = model.predict(image_array, verbose=0)[0]
            best = int(np.argmax(probabilities))
            rows.append(
                {
                    "File": file.name,
                    "Prediction": nice(classes[best]),
                    "Confidence": round(float(probabilities[best]), 4),
                }
            )
            progress.progress(
                number / len(files), text=f"Analysed {number} of {len(files)}"
            )
        progress.empty()
        results = pd.DataFrame(rows)
        a, b = st.columns(2)
        with a:
            metric_card("Images analysed", str(len(results)))
        with b:
            metric_card("Average confidence", f"{results['Confidence'].mean():.1%}")
        st.dataframe(results, use_container_width=True, hide_index=True)
        st.markdown("#### Predictions by class")
        st.bar_chart(results["Prediction"].value_counts())
        st.download_button(
            "⬇️ Download results as CSV",
            results.to_csv(index=False).encode("utf-8"),
            file_name="leaf_doctor_batch_results.csv",
            mime="text/csv",
        )
    else:
        st.info("Choose two or more leaf photos to run a batch analysis.")

# ---------- Prediction history ----------
with history_tab:
    st.subheader("Diagnosis history")
    st.markdown(
        '<p class="section-note">Predictions made during this app session.</p>',
        unsafe_allow_html=True,
    )
    if history:
        history_df = pd.DataFrame(list(history.values()))
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download history as CSV",
            history_df.to_csv(index=False).encode("utf-8"),
            file_name="leaf_doctor_history.csv",
            mime="text/csv",
        )
    else:
        st.info("No diagnoses in this session yet. Visit the Diagnose tab to get started.")

# ---------- Model performance ----------
with performance_tab:
    st.subheader("Model performance")
    st.markdown(
        '<p class="section-note">Evaluation outputs saved during model training.</p>',
        unsafe_allow_html=True,
    )
    if os.path.exists("report.txt"):
        with open("report.txt", "r", encoding="utf-8") as file:
            st.text(file.read())
    else:
        st.warning("report.txt was not found in the project folder.")

    image_left, image_right = st.columns(2)
    with image_left:
        if os.path.exists("history.png"):
            st.image("history.png", caption="Training history", use_container_width=True)
    with image_right:
        if os.path.exists("confusion_matrix.png"):
            st.image(
                "confusion_matrix.png",
                caption="Confusion matrix",
                use_container_width=True,
            )

st.markdown(
    '<div class="footer">Leaf Doctor • AI-assisted plant leaf classification • Verify important crop decisions with an agricultural expert.</div>',
    unsafe_allow_html=True,
)
