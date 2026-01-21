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

    print(f"Loaded {len(train_ds)} MRI volumes (train)")
    print(f"Loaded {len(val_ds)} MRI volumes (val)")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    # ----------------------
    # Class weights (stable)
    # ----------------------
    labels = [sample[1] for sample in train_ds.samples]
    class_counts = np.bincount(labels, minlength=NUM_CLASSES)

    total = class_counts.sum()
    class_weights = total / (class_counts + 1e-6)
    class_weights = class_weights / class_weights.mean()

    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

    print("Class counts:", class_counts)
    print("Class weights:", class_weights.tolist())

    # ----------------------
    # Setup
    # ----------------------
    model = Small3DCNN(num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_acc = 0.0

    # ======================
    # EPOCH LOOP
    # ======================
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
        for x, y, _ in pbar:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        avg_loss = running_loss / len(train_loader)

        # ======================
        # VALIDATION
        # ======================
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for x, y, _ in val_loader:
                x = x.to(DEVICE)
                y = y.to(DEVICE)

                logits = model(x)
                preds = torch.argmax(logits, dim=1)

                correct += (preds == y).sum().item()
                total += y.size(0)

        val_acc = correct / total

        print(f"Epoch {epoch} | Train loss: {avg_loss:.4f} | Val acc: {val_acc:.4f}")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "num_classes": NUM_CLASSES
            }, MODEL_SAVE_PATH)

    print("Training completed. Best val acc:", best_val_acc)

# ======================
# ENTRY
# ======================
if __name__ == "__main__":
    train()
