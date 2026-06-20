# 🌿 Ayurvedic Medicinal Leaf Classification

A deep learning-based image classification system for identifying Ayurvedic medicinal plants from leaf images using **EfficientNet-B0** and **ArcFace Loss**.

---

## 📌 Project Overview

This project aims to automatically classify Ayurvedic medicinal leaves from images using deep learning. The model leverages **transfer learning** with EfficientNet-B0 and **ArcFace Loss** to learn highly discriminative feature representations for accurate plant classification.

---

## 🚀 Features

- 🌱 Ayurvedic medicinal leaf classification
- 🧠 EfficientNet-B0 backbone
- 🎯 ArcFace Loss
- 🔄 Transfer Learning
- 📷 Data Augmentation
- ⚖️ Weighted Random Sampling
- 📊 Confusion Matrix Evaluation
- 📈 Classification Report

---

## 🛠️ Tech Stack

- Python
- PyTorch
- Torchvision
- timm
- NumPy
- Scikit-learn
- Matplotlib
- Pillow (PIL)

---

## 📂 Project Structure

```text
Ayurvedic-Leaf-Classification
│
├── outputs_cpu_arcface/
│   ├── class_to_idx.json
│   ├── cm_test_arcface.png
│   └── cm_val_arcface.png
│
├── splits/
│   ├── train.txt
│   ├── val.txt
│   └── test.txt
│
├── train.py
├── test.py
├── evaluate.py
├── split.py
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 🧠 Model Architecture

- Backbone: EfficientNet-B0
- Loss Function: ArcFace Loss
- Optimizer: AdamW
- Learning Rate Scheduler: Cosine Annealing LR
- Framework: PyTorch

---

## 📊 Evaluation

The model performance is evaluated using:

- Accuracy
- Classification Report
- Confusion Matrix

### Validation Confusion Matrix

![Validation Confusion Matrix](outputs_cpu_arcface/cm_val_arcface.png)

### Test Confusion Matrix

![Test Confusion Matrix](outputs_cpu_arcface/cm_test_arcface.png)

---

## 📂 Dataset

The complete dataset (~8.5 GB) is not included in this repository due to GitHub storage limitations.

---

## 👩‍💻 Author

**Sanvi Shetty**

