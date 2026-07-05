"""
Project 2: Data Classification Using AI
Iris Flower Classification with K-Nearest Neighbors (KNN)
DecodeLabs - Industrial Training Kit (Batch 2026)

Pipeline (IPO Framework):
    INPUT   -> Load Iris dataset, Feature Scaling
    PROCESS -> Train/Test Split (80/20), KNN Algorithm
    OUTPUT  -> Confusion Matrix, Accuracy, Precision, Recall, F1 Score
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

RANDOM_STATE = 42
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


# ---------------------------------------------------------------
# 1. INPUT — Load & Understand the Dataset
# ---------------------------------------------------------------
section("STEP 1 : LOAD & UNDERSTAND THE IRIS DATASET")

iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

df = pd.DataFrame(X, columns=feature_names)
df["species"] = [target_names[i] for i in y]

print(f"Samples      : {X.shape[0]}")
print(f"Features     : {X.shape[1]}  -> {feature_names}")
print(f"Classes ({len(target_names)}) : {list(target_names)}")
print("\nClass distribution:")
print(df["species"].value_counts())
print("\nFirst 5 rows:")
print(df.head())
print("\nStatistical summary:")
print(df.describe())

df.to_csv(os.path.join(OUTPUT_DIR, "iris_dataset.csv"), index=False)

# ---------------------------------------------------------------
# 2. Train / Test Split (with shuffle to remove order bias)
# ---------------------------------------------------------------
section("STEP 2 : TRAIN / TEST SPLIT (80 / 20)")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y, shuffle=True
)
print(f"Training set : {X_train.shape[0]} samples")
print(f"Test set     : {X_test.shape[0]} samples")

# ---------------------------------------------------------------
# 3. Feature Scaling — StandardScaler (mean=0, variance=1)
# ---------------------------------------------------------------
section("STEP 3 : FEATURE SCALING (StandardScaler)")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"Train mean ≈ {X_train_scaled.mean():.4f} | Train std ≈ {X_train_scaled.std():.4f}")

# ---------------------------------------------------------------
# 4. Choose Optimal K (Elbow method on error rate)
# ---------------------------------------------------------------
section("STEP 4 : TUNING K  (Elbow Method)")

k_range = range(1, 26)
error_rates = []
for k in k_range:
    knn_k = KNeighborsClassifier(n_neighbors=k)
    knn_k.fit(X_train_scaled, y_train)
    pred_k = knn_k.predict(X_test_scaled)
    error_rates.append(np.mean(pred_k != y_test))

best_k = int(k_range[int(np.argmin(error_rates))])
print(f"Optimal K found = {best_k}  (error = {min(error_rates):.4f})")

plt.figure(figsize=(8, 5))
plt.plot(list(k_range), error_rates, marker="o", linestyle="--", color="teal")
plt.axvline(best_k, color="red", linestyle=":", label=f"Optimal K = {best_k}")
plt.title("Error Rate vs K Value")
plt.xlabel("K")
plt.ylabel("Error Rate")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "elbow_curve.png"), dpi=120)
plt.close()

# ---------------------------------------------------------------
# 5. Train Final KNN Model  (Instantiate -> Fit -> Predict)
# ---------------------------------------------------------------
section("STEP 5 : TRAIN KNN MODEL")

model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train_scaled, y_train)
predictions = model.predict(X_test_scaled)
print(f"Model trained with n_neighbors={best_k}")

# ---------------------------------------------------------------
# 6. OUTPUT VALIDATION — Metrics
# ---------------------------------------------------------------
section("STEP 6 : MODEL EVALUATION")

acc = accuracy_score(y_test, predictions)
cm = confusion_matrix(y_test, predictions)
report = classification_report(y_test, predictions, target_names=target_names)

print(f"Accuracy : {acc * 100:.2f}%\n")
print("Confusion Matrix:")
print(cm)
print("\nClassification Report (Precision / Recall / F1):")
print(report)

with open(os.path.join(OUTPUT_DIR, "metrics_report.txt"), "w") as f:
    f.write("Iris KNN Classification — Metrics Report\n")
    f.write("=" * 50 + "\n")
    f.write(f"Optimal K : {best_k}\n")
    f.write(f"Accuracy  : {acc * 100:.2f}%\n\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(cm) + "\n\n")
    f.write("Classification Report:\n")
    f.write(report)

# Confusion matrix plot
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
disp.plot(cmap="Blues", values_format="d")
plt.title(f"Confusion Matrix (K={best_k})")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=120)
plt.close()

# ---------------------------------------------------------------
# 7. Predict on brand-new sample
# ---------------------------------------------------------------
section("STEP 7 : PREDICT ON A NEW SAMPLE")

sample = np.array([[5.1, 3.5, 1.4, 0.2]])  # looks like Setosa
sample_scaled = scaler.transform(sample)
pred_class = model.predict(sample_scaled)[0]
print(f"Input features       : {sample.tolist()[0]}")
print(f"Predicted species    : {target_names[pred_class]}")

section("PIPELINE COMPLETE  ✅  Outputs saved in ./outputs/")
