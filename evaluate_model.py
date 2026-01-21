import os
from xml.parsers.expat import model
import numpy as np
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from oasis_dataset import OasisMRIDataset
from train_3dcnn import Small3DCNN

# =========================
# CONFIG
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = os.path.expanduser(r"~\oasis_processed")
SPLIT_ROOT = os.path.expanduser(r"~\oasis_splits")
MODEL_PATH = "best_3dcnn.pth"

CLASS_NAMES = ["CN", "MCI", "AD"]

# =========================
# EVALUATION
# =========================
def evaluate():
    test_ds = OasisMRIDataset(DATA_ROOT, os.path.join(SPLIT_ROOT, "test.txt"))
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

    print(f"Loaded {len(test_ds)} MRI volumes")

    # Load model
    model = Small3DCNN().to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    y_true = []
    y_pred = []
    subjects = []

    # =========================
    # SCAN-LEVEL
    # =========================
    with torch.no_grad():
        for x, y, subj in test_loader:
            x = x.to(DEVICE)
            logits = model(x)
            pred = torch.argmax(logits, dim=1).item()

            y_true.append(y.item())
            y_pred.append(pred)
            subjects.append(subj[0])

    print("\n========== SCAN-LEVEL EVALUATION ==========")

    print("Accuracy  :", accuracy_score(y_true, y_pred))
    print("Precision :", precision_score(y_true, y_pred, average="macro", zero_division=0))
    print("Recall    :", recall_score(y_true, y_pred, average="macro", zero_division=0))
    print("F1-score  :", f1_score(y_true, y_pred, average="macro", zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    # =========================
    # SUBJECT-LEVEL
    # =========================
    subj_true = defaultdict(list)
    subj_pred = defaultdict(list)

    for yt, yp, sid in zip(y_true, y_pred, subjects):
        subj_true[sid].append(yt)
        subj_pred[sid].append(yp)

    final_true = []
    final_pred = []

    for sid in subj_true:
        # true label is same across scans
        final_true.append(subj_true[sid][0])
        # prediction = majority vote
        final_pred.append(np.bincount(subj_pred[sid]).argmax())

    print("\n========== SUBJECT-LEVEL EVALUATION ==========")

    print("Accuracy  :", accuracy_score(final_true, final_pred))
    print("Precision :", precision_score(final_true, final_pred, average="macro", zero_division=0))
    print("Recall    :", recall_score(final_true, final_pred, average="macro", zero_division=0))
    print("F1-score  :", f1_score(final_true, final_pred, average="macro", zero_division=0))

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    evaluate()
