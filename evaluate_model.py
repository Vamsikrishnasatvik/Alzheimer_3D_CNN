import os
import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from torch.utils.data import DataLoader

from oasis_dataset import OasisMRIDataset
from train_3dcnn import Small3DCNN


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =============================
    # Load test dataset
    # =============================
    test_ds = OasisMRIDataset(
        os.path.expanduser(r"~\oasis_processed"),
        os.path.expanduser(r"~\oasis_splits\test.txt")
    )
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    # =============================
    # Load trained model
    # =============================
    model = Small3DCNN().to(device)
    model.load_state_dict(torch.load("best_3dcnn.pth", map_location=device))
    model.eval()

    y_true = []
    y_pred = []
    subjects = []

    # =============================
    # Inference
    # =============================
    with torch.no_grad():
        for x, y, subj in test_loader:
            x = x.to(device)
            logits = model(x)
            pred = torch.argmax(logits, dim=1).cpu().item()

            y_true.append(y.item())
            y_pred.append(pred)
            subjects.append(subj[0])

    # =============================
    # Metrics (scan-level)
    # =============================
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print("\n========== SCAN-LEVEL EVALUATION ==========")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-score  : {f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["CN", "AD"]))

    # =============================
    # Subject-level voting
    # =============================
    subj_dict = {}

    for s, p in zip(subjects, y_pred):
        subj_dict.setdefault(s, []).append(p)

    subj_true = []
    subj_pred = []

    for s, preds in subj_dict.items():
        vote = int(np.mean(preds) >= 0.5)
        subj_pred.append(vote)

        # ground truth from first scan
        idx = subjects.index(s)
        subj_true.append(y_true[idx])

    subj_acc = accuracy_score(subj_true, subj_pred)
    subj_prec = precision_score(subj_true, subj_pred)
    subj_rec = recall_score(subj_true, subj_pred)
    subj_f1 = f1_score(subj_true, subj_pred)

    print("\n========== SUBJECT-LEVEL EVALUATION ==========")
    print(f"Accuracy  : {subj_acc:.4f}")
    print(f"Precision : {subj_prec:.4f}")
    print(f"Recall    : {subj_rec:.4f}")
    print(f"F1-score  : {subj_f1:.4f}")


if __name__ == "__main__":
    evaluate()
