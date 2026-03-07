import os
import gdown

# Download Custom CNN model if not present
if not os.path.exists('model_custom_best.h5'):
    print("Downloading Custom model...")
    gdown.download(
        id='1k-JzACRhMeNOnLHwNWpceWS2ssL18UaK',
        output='model_custom_best.h5',
        quiet=False
    )

# Download MobileNet model if not present
if not os.path.exists('model_mobilenet.h5'):
    print("Downloading MobileNet model...")
    gdown.download(
        id='13Fu6Q-3bIbsH4WPpZwVkucGi8VN7QwdC',
        output='model_mobilenet.h5',
        quiet=False
    )

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page setup
st.set_page_config(page_title="Smart Waste Classifier", page_icon="♻️")
st.title("♻️ Smart Waste Image Classifier")
st.write("Upload a waste image and compare both models!")

# Class names
class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
emojis      = ['📦',        '🍾',    '🥫',    '📄',    '🧴',      '🗑️']

# Load both models
@st.cache_resource
def load_models():
    custom    = tf.keras.models.load_model('model_custom_best.h5')
    mobilenet = tf.keras.models.load_model('model_mobilenet.h5')
    return custom, mobilenet

custom_model, mobilenet_model = load_models()
st.success("Both models loaded!")

# Upload image
st.write("---")
uploaded_file = st.file_uploader("Upload a waste image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    # Show image
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption="Uploaded Image", width=300)

    # Prepare image
    img_resized = img.resize((224, 224))
    img_array   = np.array(img_resized) / 255.0
    img_array   = np.expand_dims(img_array, axis=0)

    st.write("---")

    # Show both results side by side
    col1, col2 = st.columns(2)

    # Custom CNN result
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

    # MobileNet result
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

    # Winner
    st.write("---")
    st.subheader("🏆 Verdict:")
    if conf_mobile > conf_custom:
        st.info(f"MobileNetV2 is more confident ({conf_mobile:.1f}% vs {conf_custom:.1f}%) — because it was pretrained on millions of images!")
    else:
        st.info(f"Custom CNN is more confident this time ({conf_custom:.1f}% vs {conf_mobile:.1f}%)")
