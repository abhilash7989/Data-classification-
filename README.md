# Project 2 — Data Classification Using AI

**DecodeLabs · Industrial Training Kit · Batch 2026**
Iris Flower Classification with **K-Nearest Neighbors (KNN)**

---

## 🎯 Goal
Build a basic classification model using a small dataset (Iris) and take it end-to-end through the supervised-learning pipeline:

> **INPUT** → **PROCESS** → **OUTPUT**

## ✅ Requirements Met
- Load and understand a dataset (Iris — 150 samples, 4 features, 3 classes)
- Split data into training and testing sets (80 / 20, stratified, shuffled)
- Apply a simple classification algorithm (KNN)
- Feature scaling with `StandardScaler` (mean = 0, variance = 1)
- Hyper-parameter tuning — optimal **K** via the Elbow method
- Evaluation with **Confusion Matrix**, **Accuracy**, **Precision**, **Recall**, **F1-Score**
- Predict on a brand-new unseen sample

## 🗂 Project Structure
```
iris_knn_classifier/
├── main.py              # full pipeline (Input → Process → Output)
├── requirements.txt     # python dependencies
├── README.md            # this file
└── outputs/             # auto-generated after running
    ├── iris_dataset.csv
    ├── elbow_curve.png
    ├── confusion_matrix.png
    └── metrics_report.txt
```

## 🚀 How to Run

```bash
# 1. Create a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the pipeline
python main.py
```

## 📊 Pipeline (IPO Framework)

| Stage | Steps |
|-------|-------|
| **INPUT** | Load Iris dataset · Explore features · Standard-scale |
| **PROCESS** | Shuffle & stratified 80/20 split · Elbow tuning · Fit KNN |
| **OUTPUT** | Confusion Matrix · Accuracy · Precision / Recall / F1 |

## 🧠 Algorithm — K-Nearest Neighbors
> *"Similar things exist in close proximity."*
For a query point, KNN looks at its **K** closest labelled neighbours in the feature space and assigns the majority class.

## 📈 Expected Result
Accuracy typically **≥ 96 %** on the Iris test set with the tuned K.

---

© 2026 DecodeLabs — Powered by Supervised Learning 🚀
