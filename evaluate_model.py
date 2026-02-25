import os
import numpy as np
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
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
os.makedirs("outputs", exist_ok=True)

# =========================
# EVALUATION
# =========================
def evaluate():
    test_ds = OasisMRIDataset(DATA_ROOT, os.path.join(SPLIT_ROOT, "test.txt"))
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    model = Small3DCNN().to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    y_true, y_pred, y_probs, subjects = [], [], [], []

    # =========================
    # SCAN-LEVEL
    # =========================
    with torch.no_grad():
        for x, y, subj in test_loader:
            x = x.to(DEVICE)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)

            y_true.append(y.item())
            y_pred.append(probs.argmax(1).item())
            y_probs.append(probs.cpu().numpy()[0])
            subjects.append(subj[0])

    print("\n========== SCAN-LEVEL ==========")
    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, average="macro"))
    print("Recall   :", recall_score(y_true, y_pred, average="macro"))
    print("F1-score :", f1_score(y_true, y_pred, average="macro"))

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
        final_true.append(subj_true[sid][0])
        final_pred.append(np.bincount(subj_pred[sid]).argmax())

    print("\n========== SUBJECT-LEVEL ==========")
    print("Accuracy :", accuracy_score(final_true, final_pred))
    print("Precision:", precision_score(final_true, final_pred, average="macro"))
    print("Recall   :", recall_score(final_true, final_pred, average="macro"))
    print("F1-score :", f1_score(final_true, final_pred, average="macro"))

    # =========================
    # SAVE OUTPUTS FOR GRAPHS
    # =========================
    np.savez(
        "outputs/metrics.npz",
        y_true=np.array(y_true),
        y_pred=np.array(y_pred),
        y_probs=np.array(y_probs)
    )

    print("\n✅ Evaluation results saved to outputs/metrics.npz")

if __name__ == "__main__":
    evaluate()
