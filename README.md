#         ♻️ Smart Waste Image Classifier

A deep learning project that classifies waste images into 6 categories using CNN and Transfer Learning.

## 📌 Project Overview
This project builds two models and compares them:
- **Custom CNN** — built from scratch
- **MobileNetV2** — transfer learning from pretrained model

## 🗂️ Classes
| Class | Emoji |
|-------|-------|
| Cardboard | 📦 |
| Glass | 🍾 |
| Metal | 🥫 |
| Paper | 📄 |
| Plastic | 🧴 |
| Trash | 🗑️ |

## 📊 Results
| Model | Accuracy |
|-------|----------|
| Custom CNN | ~73% |
| MobileNetV2 | ~91% |

## 🛠️ How to Run

### Install requirements
pip install -r requirements.txt

### Run the app
streamlit run app.py

 ## 📁 Project Structure

```
waste_classifier/
├── app.py
├── model_custom_best.h5
├── model_mobilenet.h5
├── requirements.txt
├── README.md
```

## 🧠 What I Learned
- How CNN layers work (Conv2D, MaxPooling, Dropout)
- How transfer learning works with MobileNetV2
- How to evaluate models using precision, recall, F1
- How to build a live demo with Streamlit

## 📦 Dataset
- Source: Kaggle Garbage Classification by cchangcs
- Link: https://www.kaggle.com/datasets/asdasdasdasd/garbage-classification
- Total images: 2527
- Classes: 6

## 🔧 Technologies Used
- Python
- TensorFlow / Keras
- Streamlit
- scikit-learn
- Matplotlib

## 🎥 Demo Video
👉 [Watch the demo](https://www.veed.io/view/c514bfa6-c3e4-42d5-a005-fb8cbd6cedfe?source=editor&panel=share)

## 🌐 Live Demo
👉 https://smart-waste-image-classifier-j3xz.onrender.com



