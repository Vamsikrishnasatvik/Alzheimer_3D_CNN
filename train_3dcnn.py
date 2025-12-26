import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from oasis_dataset import OasisMRIDataset


class Small3DCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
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
            nn.AdaptiveAvgPool3d(1),

            nn.Flatten(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.net(x)


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = OasisMRIDataset(
        os.path.expanduser(r"~\oasis_processed"),
        os.path.expanduser(r"~\oasis_splits\train.txt"),
    )
    val_ds = OasisMRIDataset(
        os.path.expanduser(r"~\oasis_processed"),
        os.path.expanduser(r"~\oasis_splits\val.txt"),
    )

    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=2)

    model = Small3DCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    best_val = 0.0

    for epoch in range(5):
        model.train()
        losses = []

        for x, y, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            out = model(x)

            if not torch.isfinite(out).all():
                continue

            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        model.eval()
        correct = total = 0

        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        acc = correct / total
        print(f"Epoch {epoch+1} | Train loss: {np.mean(losses):.4f} | Val acc: {acc:.4f}")

        if acc > best_val:
            best_val = acc
            torch.save(model.state_dict(), "best_3dcnn.pth")

    print("Training completed. Best val acc:", best_val)


if __name__ == "__main__":
    train()
