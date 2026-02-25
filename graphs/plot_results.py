"""
Graph Plotting for Alzheimer 3D CNN
Reads saved outputs and generates all graphs
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize

# ===============================
# LOAD SAVED DATA
# ===============================
train_curves = np.load("../outputs/train_curves.npz")
metrics = np.load("../outputs/metrics.npz")

train_acc = train_curves["train_acc"]
val_acc = train_curves["val_acc"]
train_loss = train_curves["train_loss"]

y_true = metrics["y_true"]
y_pred = metrics["y_pred"]
y_probs = metrics["y_probs"]

epochs = range(1, len(train_acc) + 1)

# ===============================
# 1. ACCURACY vs EPOCHS
# ===============================
plt.figure()
plt.plot(epochs, train_acc, label="Training Accuracy")
plt.plot(epochs, val_acc, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Accuracy vs Epochs")
plt.legend()
plt.grid(True)
plt.show()

# ===============================
# 2. LOSS vs EPOCHS
# ===============================
plt.figure()
plt.plot(epochs, train_loss, label="Training Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training Loss vs Epochs")
plt.legend()
plt.grid(True)
plt.show()

# ===============================
# 3. CONFUSION MATRIX
# ===============================
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["AD", "MCI", "NC"]
)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.show()

# ===============================
# 4. ROC–AUC CURVE
# ===============================
classes = [0, 1, 2]
y_true_bin = label_binarize(y_true, classes=classes)

plt.figure()
for i in range(len(classes)):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"Class {i} (AUC = {roc_auc:.2f})")

plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC–AUC Curve")
plt.legend()
plt.show()

# ===============================
# 5. PRECISION / RECALL / F1
# ===============================
report = classification_report(
    y_true, y_pred,
    target_names=["AD", "MCI", "NC"],
    output_dict=True
)

df = pd.DataFrame(report).transpose()
df[["precision", "recall", "f1-score"]].iloc[:3].plot(kind="bar")
plt.title("Precision / Recall / F1-score")
plt.xticks(rotation=0)
plt.grid(True)
plt.show()

print("✅ All graphs generated successfully")
