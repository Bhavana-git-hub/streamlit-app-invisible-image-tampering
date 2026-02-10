import streamlit as st
import tensorflow as tf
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
# Load trained model
# -------------------------------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "unet_casia_best.h5", compile=False
    )
    return model

model = load_model()
st.success("✅ Model loaded successfully")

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

def predict_mask(img):
    pred = model.predict(img)
    return pred[0]  # (256,256,1)

# -------------------------------------------------
# Prediction & Visualization
# -------------------------------------------------
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    img_input = preprocess_image(image)
    pred_mask = predict_mask(img_input)

    # Probability map (NO hard threshold)
    prob_map = pred_mask[:, :, 0]

    # Binary mask (for overlay only – lower threshold for visibility)
    binary_mask = (prob_map > 0.15).astype(np.uint8)

    # Create overlay
    overlay = np.array(image.resize((256, 256)))
    overlay[binary_mask == 1] = [255, 0, 0]  # red highlight

    # Layout
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📷 Input Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("🔥 Predicted Tampering Probability Map")
        st.image(
            prob_map,
            caption="Forgery Probability Map (bright = higher tampering likelihood)",
            clamp=True
        )

    with col3:
        st.subheader("🧩 Overlay Result")
        st.image(overlay, use_container_width=True)

    # -------------------------------------------------
    # Authenticity decision
    # -------------------------------------------------
    tamper_score = float(np.mean(prob_map))

    st.subheader("🧾 Authenticity Decision")

    if tamper_score > 0.05:
        st.error("⚠️ Image is TAMPERED")
    else:
        st.success("✅ Image is AUTHENTIC")

    st.write(f"**Tampering confidence score:** `{tamper_score:.4f}`")
