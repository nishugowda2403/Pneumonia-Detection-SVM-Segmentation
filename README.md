# 🩺 Viral Pneumonia Detection & Segmentation (SVM + Classical ML)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn-orange)
![Computer Vision](https://img.shields.io/badge/CV-OpenCV-green)

## 📄 Overview
This project implements a **Medical Image Analysis system** to detect Viral Pneumonia from Chest X-ray images. Unlike standard "black-box" Deep Learning approaches, this project utilizes **interpretable Classical Machine Learning**.

It employs a **Hybrid Feature Extraction** pipeline (Shape, Texture, and Statistical features) fed into a **Support Vector Machine (SVM)** classifier. Additionally, it includes an **Image Segmentation module** to isolate lung regions.

## 🚀 Key Features
* **Hybrid Feature Extraction:**
    * **HOG (Histogram of Oriented Gradients):** Captures object shape/edges.
    * **LBP (Local Binary Patterns):** Analyzes surface texture anomalies.
    * **GLCM:** Measures contrast and homogeneity.
* **SVM Classification:** Uses an RBF kernel for high-margin separation.
* **Automated Segmentation:** Implements **Otsu's Binarization** and **Watershed Algorithm** to isolate lung regions.
* **Interactive UI:** Deployed with **Gradio** for real-time testing.

## 🛠️ Tech Stack
* **Language:** Python
* **Libraries:** OpenCV, Scikit-Learn, Scikit-Image, Gradio, NumPy, Pandas

## ⚙️ How to Run
1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/nishugowda24/Pneumonia-Detection-System.git](https://github.com/nishugowda24/Pneumonia-Detection-System.git)
    cd Pneumonia-Detection-System
    ```
2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **Run the application:**
    ```bash
    python app.py
    ```

## 📈 Results
* **Accuracy:** ~90% (Test Set)
* **Segmentation:** Successfully isolates lung regions from background noise.