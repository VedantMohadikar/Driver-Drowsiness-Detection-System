# 🚗 Driver Drowsiness Detection System

An intelligent, real-time **Driver Monitoring System** built using **Machine Learning, Deep Learning, and Computer Vision**, designed to detect driver fatigue and prevent accidents by analyzing eye closure, yawning behavior, and attention patterns.

---

## 🧠 Overview

This project implements a **production-ready AI pipeline** that detects driver drowsiness using:

* 👁️ Eye state detection (Open / Closed)
* 😴 Yawn detection via mouth analysis
* 🎥 Real-time webcam monitoring
* 🚨 Alert system for fatigue detection

The system leverages advanced deep learning architectures and real-time inference to ensure high accuracy and responsiveness.

---

## 🚀 Features

* ✅ Real-time face, eye, and mouth tracking
* ✅ Eye closure detection using CNN models
* ✅ Yawning detection for fatigue analysis
* ✅ Mobile phone detection using YOLOv3
* ✅ FPS-optimized real-time processing
* ✅ Multi-model support (ResNet, MobileNet, ConvNeXt)
* ✅ Edge-ready deployment (TFLite supported)

---

## 🛠️ Tech Stack

### 👨‍💻 Languages

* Python

### ⚙️ Technologies & Libraries

* PyTorch
* TensorFlow / Keras
* OpenCV
* MediaPipe
* NumPy
* Pillow

### 🤖 Models Used

* MobileNetV2 (Efficient lightweight model)
* ResNet (Deep feature extraction)
* ConvNeXt (Modern CNN architecture)
* YOLOv3 (Object detection for phone usage)

---

## 📊 Model Training Details

* 📥 Dataset: MRL Eye Dataset (~84K images)
* 🧮 Input Size: 224 × 224
* ⚙️ Optimizer: Adam
* 🎯 Loss Function: Categorical Crossentropy
* 🔁 Training Strategy:

  * Stage 1: Train classification head
  * Stage 2: Fine-tune full model

### 📈 Performance Metrics

* Accuracy
* Precision
* Recall
* AUC Score

---

## 🧪 How It Works

1. 🎥 Capture live video feed
2. 🧍 Detect face using MediaPipe
3. 👁️ Extract eye and mouth regions
4. 🤖 Run deep learning models for prediction
5. ⚠️ Trigger alert if drowsiness detected

---

## ▶️ Usage

### 1️⃣ Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/driver-drowsiness-detection-system.git
cd driver-drowsiness-detection-system
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run Real-Time Detection

```bash
python net_based.py
```

### 4️⃣ Train Model (Optional)

```bash
python ddCNN.py
```

---

## 📂 Project Structure

```
├── train.py                 # YOLO-based detection
├── net_based.py             # Real-time ML inference
├── realtime_detection.py    # Optimized threaded pipeline
├── ddCNN.ipynb             # Training pipeline (TensorFlow)
├── requirements.txt
├── yolov3.cfg
├── coco.names
```

---

## 🎯 Applications

* 🚗 Driver safety systems
* 🛣️ Accident prevention
* 🧠 Smart surveillance systems
* 🚘 Automotive AI integration

---

## 🔮 Future Improvements

* 🔊 Advanced alert system (voice + vibration)
* 📱 Mobile app integration
* 🌐 Cloud-based monitoring dashboard
* 🧠 Transformer-based vision models

---

## 👨‍💻 Author

**Vedant Mohadikar**
AI | ML | Generative AI Enthusiast

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub!
