"""Streamlit app: PPE object detection with a fine-tuned YOLO11n model (best.pt)."""
import io
import os

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="PPE Detection (YOLO11n)", layout="wide")

MODEL_PATH = os.environ.get("MODEL_PATH", "best.pt")      # fine-tuned weights, NOT yolo11n.pt
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "")        # optional: "username/ppe-yolo11n"


@st.cache_resource
def load_model():
    path = MODEL_PATH
    if not os.path.exists(path) and HF_MODEL_REPO:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=HF_MODEL_REPO, filename="best.pt")
    if not os.path.exists(path):
        st.error("best.pt not found. Put it next to app.py or set HF_MODEL_REPO.")
        st.stop()
    return YOLO(path)


model = load_model()

st.title("PPE Detection with Fine-tuned YOLO11n")
st.caption("Upload an image of a construction site / worker to detect protective equipment.")

conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
st.sidebar.write("Classes:", ", ".join(model.names.values()))

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if file is not None:
    image = Image.open(file).convert("RGB")
    results = model.predict(np.array(image), conf=conf, verbose=False)
    r = results[0]
    annotated = cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB)   # plot() returns BGR

    left, right = st.columns(2)
    left.subheader("Original image")
    left.image(image, use_container_width=True)
    right.subheader("Detections")
    right.image(annotated, use_container_width=True)

    n = len(r.boxes)
    st.metric("Total detected objects", n)
    st.caption(f"Inference time: {r.speed['inference']:.1f} ms")

    if n:
        rows = [
            {"Label": model.names[int(b.cls)], "Confidence": round(float(b.conf), 3)}
            for b in r.boxes
        ]
        st.table(rows)

    buf = io.BytesIO()
    Image.fromarray(annotated).save(buf, format="PNG")
    st.download_button("Download result image", buf.getvalue(),
                       file_name="detection_result.png", mime="image/png")
else:
    st.info("Please upload an image to start.")
