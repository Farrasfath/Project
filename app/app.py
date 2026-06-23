import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# =========================
# CONFIG
# =========================

st.set_page_config(
    page_title="Vehicle Classifier",
    page_icon="🚗",
    layout="centered"
)

# =========================
# LOAD MODEL
# =========================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "vehicle_classifier.keras"
)

model = tf.keras.models.load_model(MODEL_PATH)

# =========================
# CLASS NAMES
# =========================

class_names = [
    "Bus 🚌",
    "Car 🚗",
    "Truck 🚚",
    "Motorcycle 🏍️"
]

# =========================
# TITLE
# =========================

st.title("🚗 Vehicle Classification App")

st.write(
    """
    Aplikasi klasifikasi kendaraan menggunakan
    Transfer Learning MobileNetV2.

    Kelas kendaraan:
    - Bus 🚌
    - Car 🚗
    - Truck 🚚
    - Motorcycle 🏍️
    """
)

st.divider()

# =========================
# FILE UPLOAD
# =========================

uploaded_file = st.file_uploader(
    "Upload gambar kendaraan",
    type=["jpg", "jpeg", "png"]
)

# =========================
# PREDICTION
# =========================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Input Image",
            use_container_width=True
        )

    img = image.resize((224, 224))

    img_array = np.array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = preprocess_input(
        img_array
    )

    prediction = model.predict(
        img_array,
        verbose=0
    )

    predicted_index = np.argmax(
        prediction
    )

    confidence = (
        np.max(prediction) * 100
    )

    predicted_class = class_names[
        predicted_index
    ]

    with col2:

        st.success(
            f"Prediction: {predicted_class}"
        )

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

    st.divider()

    st.subheader("Top Predictions")

    probs = prediction[0]

    top_idx = probs.argsort()[::-1]

    for idx in top_idx:

        st.progress(
            float(probs[idx])
        )

        st.write(
            f"{class_names[idx]} "
            f"({probs[idx] * 100:.2f}%)"
        )