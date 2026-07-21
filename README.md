# 🩻 AI-Based Pneumonia Detection System

An AI-powered web application that analyzes chest X-ray images using a deep learning model to assist in the detection of pneumonia.

The application uses a pretrained EfficientNetB0-based convolutional neural network (CNN) trained on chest X-ray images to classify uploaded X-rays as **Normal** or **Pneumonia**.

The system also provides an AI-based severity estimation, confidence score, and downloadable PDF report.

---

## 🚀 Features

- 🩻 Upload chest X-ray images
- 🤖 AI-based pneumonia detection
- 📊 Prediction confidence score
- 🩺 AI-based severity estimation
- 📄 Generate and download PDF analysis reports
- 🎨 User-friendly Streamlit interface
- ⚡ Fast image analysis
- 📱 Responsive web-based application
- ⚠️ Medical disclaimer for safe usage

---

## 🧠 Technology Stack

### Programming Language
- Python

### Deep Learning
- TensorFlow
- Keras
- EfficientNetB0

### Web Framework
- Streamlit

### Image Processing
- Pillow
- NumPy

### Report Generation
- ReportLab

### Development Tools
- Visual Studio Code
- Git
- GitHub

### Deployment
- Streamlit Community Cloud

---

## 🏗️ System Architecture

```text
                User
                  │
                  ▼
       Upload Chest X-ray
                  │
                  ▼
          Image Preprocessing
         (Resize & Normalize)
                  │
                  ▼
        EfficientNetB0 Model
                  │
                  ▼
        AI Pneumonia Prediction
                  │
          ┌───────┴────────┐
          │                │
          ▼                ▼
       NORMAL          PNEUMONIA
          │                │
          └───────┬────────┘
                  │
                  ▼
         Confidence Score
                  │
                  ▼
       AI Severity Estimation
                  │
                  ▼
          PDF Report
                  │
                  ▼
              User