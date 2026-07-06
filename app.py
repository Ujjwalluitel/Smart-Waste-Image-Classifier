import os
import requests
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Smart Waste Classifier",
    page_icon="♻️",
    layout="wide"
)

HF_USER = "Yogesh123455"
BASE_URL = f"https://huggingface.co/{HF_USER}/waste-classifier-models/resolve/main"
MODELS = {
    "Custom CNN": "model_custom_best.h5",
    "MobileNetV2": "model_mobilenet.h5",
}

class_names = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
emojis = ["📦", "🍾", "🥫", "📄", "🧴", "🗑️"]

st.title("♻️ Smart Waste Image Classifier")
st.markdown(
    "Upload a photo of waste and compare predictions from a custom CNN and MobileNetV2."
)

with st.sidebar:
    st.header("How it works")
    st.write(
        "1. Upload an image of waste.\n"
        "2. The app runs both models.\n"
        "3. Compare predictions, confidence scores, and agreement."
    )
    st.write("---")
    st.subheader("Waste categories")
    for emoji, label in zip(emojis, class_names):
        st.write(f"{emoji} {label.capitalize()}")
    st.write("---")
    st.write("Model files are downloaded automatically if missing.")
    st.write("If the app stalls, refresh the page after the download finishes.")


def download_model(url, output_path):
    st.info(f"Downloading model: {os.path.basename(output_path)}")
    headers = {"Accept": "application/octet-stream"}
    response = requests.get(url, stream=True, headers=headers, timeout=30)
    response.raise_for_status()
    with open(output_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=32768):
            if chunk:
                f.write(chunk)
    size_mb = os.path.getsize(output_path) / 1024 / 1024
    st.success(f"Downloaded {os.path.basename(output_path)} ({size_mb:.1f} MB)")


def ensure_model_files():
    for filename in MODELS.values():
        if not os.path.exists(filename):
            download_model(f"{BASE_URL}/{filename}", filename)


@st.cache_resource
def load_models():
    import h5py

    def fix_batch_shape(filepath):
        size = os.path.getsize(filepath)
        if size < 1_000_000:
            st.error(
                f"{filepath} appears too small ({size} bytes). The download may have failed."
            )
            return False

        try:
            with h5py.File(filepath, "r+") as f:
                model_config = f.attrs.get("model_config")
                if model_config is None:
                    return True
                if isinstance(model_config, bytes):
                    model_config = model_config.decode("utf-8")
                model_config = model_config.replace(
                    '"batch_shape"', '"batch_input_shape"'
                )
                f.attrs["model_config"] = model_config.encode("utf-8")
            return True
        except Exception as error:
            st.error(f"Could not fix {filepath}: {error}")
            return False

    for filepath in MODELS.values():
        if not fix_batch_shape(filepath):
            st.stop()

    custom_model = tf.keras.models.load_model("model_custom_best.h5", compile=False)
    mobilenet_model = tf.keras.models.load_model("model_mobilenet.h5", compile=False)
    return custom_model, mobilenet_model


def normalize_prediction(raw_scores):
    raw_scores = np.asarray(raw_scores).astype(np.float32)
    if raw_scores.ndim == 2 and raw_scores.shape[0] == 1:
        raw_scores = raw_scores[0]
    if np.all(raw_scores >= 0) and abs(np.sum(raw_scores) - 1.0) < 1e-3:
        return raw_scores
    return tf.nn.softmax(raw_scores).numpy()


def format_prediction(name, emoji, probs):
    top_index = int(np.argmax(probs))
    top_label = class_names[top_index]
    top_confidence = float(probs[top_index] * 100)
    return {
        "model": name,
        "emoji": emoji,
        "label": top_label,
        "confidence": top_confidence,
        "scores": probs,
    }


def render_probabilities(probs):
    for index, label in enumerate(class_names):
        st.write(f"{emojis[index]} **{label.capitalize()}** — {probs[index] * 100:.1f}%")
        st.progress(float(probs[index]))


ensure_model_files()
custom_model, mobilenet_model = load_models()

uploaded_file = st.file_uploader("Upload a waste image", type=["jpg", "jpeg", "png"])

if uploaded_file is None:
    st.info("Upload an image to see model predictions.")
    st.stop()

image = Image.open(uploaded_file).convert("RGB")
st.image(image, caption="Uploaded image", width=360)

image_resized = image.resize((224, 224))
image_array = np.array(image_resized, dtype=np.float32) / 255.0
image_array = np.expand_dims(image_array, axis=0)

raw_custom = custom_model.predict(image_array, verbose=0)
raw_mobile = mobilenet_model.predict(image_array, verbose=0)
probs_custom = normalize_prediction(raw_custom)
probs_mobile = normalize_prediction(raw_mobile)

custom_result = format_prediction("Custom CNN", "🧠", probs_custom)
mobile_result = format_prediction("MobileNetV2", "🚀", probs_mobile)

left_col, right_col = st.columns(2)
with left_col:
    st.subheader("Custom CNN")
    st.success(f"{custom_result['emoji']} {custom_result['label'].upper()}")
    st.metric("Confidence", f"{custom_result['confidence']:.1f}%")
    st.write("**Probability distribution**")
    render_probabilities(custom_result["scores"])

with right_col:
    st.subheader("MobileNetV2")
    st.success(f"{mobile_result['emoji']} {mobile_result['label'].upper()}")
    st.metric("Confidence", f"{mobile_result['confidence']:.1f}%")
    st.write("**Probability distribution**")
    render_probabilities(mobile_result["scores"])

st.write("---")
st.subheader("🏆 Model comparison")

if custom_result["label"] == mobile_result["label"]:
    average_confidence = (
        custom_result["confidence"] + mobile_result["confidence"]
    ) / 2.0
    st.success(
        f"Both models agree on **{custom_result['label'].upper()}** with an average confidence of {average_confidence:.1f}%.")
else:
    st.warning(
        f"Models disagree: Custom CNN predicts **{custom_result['label'].upper()}** "
        f"({custom_result['confidence']:.1f}%), while MobileNetV2 predicts "
        f"**{mobile_result['label'].upper()}** ({mobile_result['confidence']:.1f}%)."
    )

if mobile_result["confidence"] > custom_result["confidence"]:
    st.info(
        f"MobileNetV2 is more confident on this image by {mobile_result['confidence'] - custom_result['confidence']:.1f} percentage points."
    )
else:
    st.info(
        f"Custom CNN is more confident on this image by {custom_result['confidence'] - mobile_result['confidence']:.1f} percentage points."
    )
