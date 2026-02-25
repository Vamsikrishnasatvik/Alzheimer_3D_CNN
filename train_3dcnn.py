import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from oasis_dataset import OasisMRIDataset

# ======================
# CONFIG
# ======================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 10
BATCH_SIZE = 4
LR = 1e-4
NUM_CLASSES = 3   # CN, MCI, AD

DATA_ROOT = os.path.expanduser(r"~\oasis_processed")
SPLIT_ROOT = os.path.expanduser(r"~\oasis_splits")
MODEL_SAVE_PATH = "best_3dcnn.pth"

os.makedirs("outputs", exist_ok=True)

# ======================
# MODEL
# ======================
class Small3DCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(2),

            nn.Conv3d(16, 32, 3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2),

            nn.Conv3d(32, 64, 3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(1)
        )

        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

# ======================
# TRAINING
# ======================
def train():
    print("Loading datasets...")

    train_ds = OasisMRIDataset(DATA_ROOT, os.path.join(SPLIT_ROOT, "train.txt"))
    val_ds   = OasisMRIDataset(DATA_ROOT, os.path.join(SPLIT_ROOT, "val.txt"))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=1, shuffle=False)

    # ----------------------
    # Class weights
    # ----------------------
    labels = [sample[1] for sample in train_ds.samples]
    class_counts = np.bincount(labels, minlength=NUM_CLASSES)

    weights = class_counts.sum() / (class_counts + 1e-6)
    weights = weights / weights.mean()
    weights = torch.tensor(weights, dtype=torch.float32).to(DEVICE)

    # ----------------------
    # Setup
    # ----------------------
    model = Small3DCNN(NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_acc = 0.0

    train_losses = []
    train_accs = []
    val_accs = []

    # ======================
    # EPOCH LOOP
    # ======================
    for epoch in range(1, EPOCHS + 1):
        model.train()
        correct = 0
        total = 0
        running_loss = 0.0

        for x, y, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)

        train_loss = running_loss / len(train_loader)
        train_acc = correct / total

        # ======================
        # VALIDATION
        # ======================
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                preds = model(x).argmax(1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        val_acc = correct / total

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch {epoch} | Train Loss {train_loss:.4f} | "
              f"Train Acc {train_acc:.4f} | Val Acc {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({"model_state": model.state_dict()}, MODEL_SAVE_PATH)

    # ======================
    # SAVE CURVES
    # ======================
    np.savez(
        "outputs/train_curves.npz",
        train_loss=train_losses,
        train_acc=train_accs,
        val_acc=val_accs
    )

    print("Training completed. Best Val Acc:", best_val_acc)

if __name__ == "__main__":
    train()
