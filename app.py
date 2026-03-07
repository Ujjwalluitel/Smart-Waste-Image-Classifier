import os
import requests
import streamlit as st

# MUST be first streamlit command
st.set_page_config(page_title="Smart Waste Classifier", page_icon="♻️")

# Download model function
def download_model(url, output_path):
    st.write(f"⏳ Downloading {output_path}...")
    # Add header to force LFS download from Hugging Face
    headers = {"Accept": "application/octet-stream"}
    response = requests.get(url, stream=True, headers=headers)
    with open(output_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=32768):
            if chunk:
                f.write(chunk)
    # Check file size — if too small it means wrong file downloaded
    size = os.path.getsize(output_path)
    st.write(f"✅ {output_path} ready! Size: {size / 1024 / 1024:.1f} MB")

# Hugging Face
HF_USER = "Yogesh123455"
BASE_URL = f"https://huggingface.co/{HF_USER}/waste-classifier-models/resolve/main"

# Download if not present
if not os.path.exists('model_custom_best.h5'):
    download_model(f"{BASE_URL}/model_custom_best.h5", 'model_custom_best.h5')

if not os.path.exists('model_mobilenet.h5'):
    download_model(f"{BASE_URL}/model_mobilenet.h5", 'model_mobilenet.h5')

import tensorflow as tf
import numpy as np
from PIL import Image

# Title
st.title("♻️ Smart Waste Image Classifier")
st.write("Upload a waste image and compare both models!")

# Class names
class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
emojis      = ['📦', '🍾', '🥫', '📄', '🧴', '🗑️']

# Load both models
@st.cache_resource
def load_models():
    import h5py

    def fix_batch_shape(filepath):
        # Check file is valid h5 first
        size = os.path.getsize(filepath)
        if size < 1000000:  # less than 1MB means wrong file
            st.error(f"{filepath} is too small ({size} bytes) — download failed!")
            return False
        
        try:
            with h5py.File(filepath, 'r+') as f:
                model_config = f.attrs.get('model_config')
                if model_config is None:
                    return True
                if isinstance(model_config, bytes):
                    model_config = model_config.decode('utf-8')
                model_config = model_config.replace(
                    '"batch_shape"', '"batch_input_shape"'
                )
                f.attrs['model_config'] = model_config.encode('utf-8')
            return True
        except Exception as e:
            st.error(f"Could not fix {filepath}: {e}")
            return False

    # Fix both files
    ok1 = fix_batch_shape('model_custom_best.h5')
    ok2 = fix_batch_shape('model_mobilenet.h5')

    if not ok1 or not ok2:
        st.stop()

    custom    = tf.keras.models.load_model('model_custom_best.h5', compile=False)
    mobilenet = tf.keras.models.load_model('model_mobilenet.h5',   compile=False)
    return custom, mobilenet

if os.path.exists('model_custom_best.h5') and os.path.exists('model_mobilenet.h5'):
    custom_model, mobilenet_model = load_models()
    st.success("Both models loaded!")
else:
    st.error("Models not found! Please refresh.")
    st.stop()

# Upload image
st.write("---")
uploaded_file = st.file_uploader("Upload a waste image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption="Uploaded Image", width=300)

    img_resized = img.resize((224, 224))
    img_array   = np.array(img_resized) / 255.0
    img_array   = np.expand_dims(img_array, axis=0)

    st.write("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🧠 Custom CNN")
        pred_custom  = custom_model.predict(img_array)
        top_custom   = np.argmax(pred_custom)
        label_custom = class_names[top_custom]
        emoji_custom = emojis[top_custom]
        conf_custom  = pred_custom[0][top_custom] * 100

        st.success(f"{emoji_custom} **{label_custom.upper()}**")
        st.metric("Confidence", f"{conf_custom:.1f}%")

        st.write("All probabilities:")
        for i in range(len(class_names)):
            st.write(f"{emojis[i]} {class_names[i]}")
            st.progress(float(pred_custom[0][i]))

    with col2:
        st.subheader("🚀 MobileNetV2")
        pred_mobile  = mobilenet_model.predict(img_array)
        top_mobile   = np.argmax(pred_mobile)
        label_mobile = class_names[top_mobile]
        emoji_mobile = emojis[top_mobile]
        conf_mobile  = pred_mobile[0][top_mobile] * 100

        st.success(f"{emoji_mobile} **{label_mobile.upper()}**")
        st.metric("Confidence", f"{conf_mobile:.1f}%")

        st.write("All probabilities:")
        for i in range(len(class_names)):
            st.write(f"{emojis[i]} {class_names[i]}")
            st.progress(float(pred_mobile[0][i]))

    st.write("---")
    st.subheader("🏆 Verdict:")
    if conf_mobile > conf_custom:
        st.info(f"MobileNetV2 is more confident ({conf_mobile:.1f}% vs {conf_custom:.1f}%)")
    else:
        st.info(f"Custom CNN is more confident this time ({conf_custom:.1f}% vs {conf_mobile:.1f}%)")
