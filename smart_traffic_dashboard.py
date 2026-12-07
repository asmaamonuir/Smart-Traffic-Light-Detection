import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import os
st.set_page_config(
    page_title="Smart Traffic Light Detection",
    page_icon="🚦",
    layout="wide"
)
st.title("🚦 Smart Traffic Light Detection")
st.write("AI-Based Traffic Light Detection using YOLO11")

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "best_traffic_model.pt"
)
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)
if not os.path.exists(MODEL_PATH):
    st.error("Model file not found!")
    st.stop()
model = load_model()
st.success("YOLO11 Model Loaded Successfully!")

uploaded_file = st.file_uploader(
    "Upload a Traffic Image",
    type=["jpg", "jpeg", "png"]
)
confidence = st.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.25,
    step=0.05
)
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)
    if st.button("Detect Traffic Lights"):
        with st.spinner("Detecting..."):
            results = model.predict(
                source=image,
                conf=confidence
            )
            result = results[0]
            detected_image = result.plot()[:, :, ::-1]
        with col2:
            st.subheader("Detection Results")
            st.image(
                detected_image,
                use_container_width=True
            )
        st.subheader("Detected Objects")
        if len(result.boxes) > 0:
            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                conf = float(box.conf[0])

                st.write(
                    f"🚦 {class_name} | Confidence: {conf:.2%}"
                )
        else:
            st.warning("No Traffic Lights Detected.")