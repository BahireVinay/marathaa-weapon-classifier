# ⚔️ Maratha Warfield Weapon Classifier
https://maratha-weapon-classifier.streamlit.app
https://maratha-weapon-classifier.vercel.app/
An end-to-end, containerized Computer Vision microservice designed to automate the triage and identification of historical artifacts. 

## 📌 Project Overview
Manual cataloging of museum artifacts is a severe operational bottleneck requiring rare, expensive domain expertise. This project provides a rapid AI-assisted triage engine. By leveraging a custom-trained Convolutional Neural Network (YOLOv8-classification), the system identifies 15 distinct classes of Maratha-era weaponry, presenting historians with Top-1 and Top-5 visual matches to accelerate digital preservation workflows.

## 🧠 Model & Data Engineering
* **Dataset Curation:** Physically collected and web-scraped 1,787 images across 15 unbalanced weapon categories.
* **Stratified Splitting:** Engineered a strict 70:15:15 partition (Train/Val/Test) per class to prevent data leakage and ensure fair evaluation across minority classes.
* **Transfer Learning:** Fine-tuned a lightweight `yolov8s-cls` backbone at a 512x512 resolution to capture fine hilt and blade contours while keeping the export size under 11MB for edge deployment.
* **Out-of-Distribution (OOD) Handling:** Implemented a strict 60% Softmax confidence threshold in the inference layer to actively catch and flag non-weapon images, mitigating neural network overconfidence.

## 🏗️ System Architecture
* **Frontend:** Interactive Streamlit dashboard with Plotly telemetry visualizations.
* **Inference Engine:** PyTorch / Ultralytics YOLO.
* **Persistence:** Automated SQLite database logging (timestamp, predicted class, confidence score, inference latency) for model monitoring and data-drift analysis.
* **Deployment:** Fully containerized using Docker, with OpenCV system dependencies explicitly managed for cross-platform portability.

## 🚀 Quick Start (Docker)

1. Clone the repository:
   ```bash
   git clone [https://github.com/yourusername/maratha-weapon-classifier.git](https://github.com/yourusername/maratha-weapon-classifier.git)
   cd maratha-weapon-classifier
