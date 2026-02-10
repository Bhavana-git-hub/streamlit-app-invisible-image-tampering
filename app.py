import streamlit as st
import numpy as np
import cv2
from PIL import Image

# -------------------------------------------------
# Page configuration
# -------------------------------------------------
st.set_page_config(
    page_title="AI-Based Image Tampering Detection",
    layout="wide"
)

st.title("🔍 AI-Based Invisible Image Tampering Detection & Localization")
st.write(
    "Upload an image to detect whether it is **authentic or tampered** and "
    "visualize the predicted forged regions."
)

# -------------------------------------------------
# DEMO MODE (model not loaded in cloud)
# -------------------------------------------------
model = None
st.warning(
    "⚠️ Demo Mode Enabled: Trained model is not loaded in cloud deployment "
    "due to large file size constraints."
)

# -------------------------------------------------
# Image upload
# -------------------------------------------------
uploaded_file = st.file_uploader(
    "📤 Upload an image",
    type=["jpg", "jpeg", "png", "tif"]
)

# -------------------------------------------------
# Helper functions
# -------------------------------------------------
def preprocess_image(image):
    img = np.array(image)
    img = cv2.resize(img, (256, 256))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def demo_predict_mask(img):
    """
    DEMO prediction:
    Generates a synthetic probability map
    to simulate model output.
    """
    noise = np.random.rand(256, 256)
    prob_map = cv2.GaussianBlur(noise, (31, 31), 0)
    return prob_map

# -------------------------------------------------
# Prediction & Visualization
# -------------------------------------------------
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    img_input = preprocess_image(image)

    # DEMO prediction
    prob_map = demo_predict_mask(img_input)

    # Binary mask (visualization only)
    binary_mask = (prob_map > 0.6).astype(np.uint8)

    # Create overlay
    overlay = np.array(image.resize((256, 256)))
    overlay[binary_mask == 1] = [255, 0, 0]  # red highlight

    # Layout
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📷 Input Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("🔥 Tampering Probability Map (Demo)")
        st.image(
            prob_map,
            caption="Simulated Forgery Probability Map",
            clamp=True
        )

    with col3:
        st.subheader("🧩 Overlay Result (Demo)")
        st.image(overlay, use_container_width=True)

    # -------------------------------------------------
    # Authenticity decision (demo logic)
    # -------------------------------------------------
    tamper_score = float(np.mean(prob_map))

    st.subheader("🧾 Authenticity Decision (Demo)")

    if tamper_score > 0.55:
        st.error("⚠️ Image is LIKELY TAMPERED (Demo)")
    else:
        st.success("✅ Image is LIKELY AUTHENTIC (Demo)")

    st.write(f"**Tampering confidence score (demo):** `{tamper_score:.4f}`")

else:
    st.info("👆 Please upload an image to begin analysis.")
