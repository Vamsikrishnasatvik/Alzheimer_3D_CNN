import os
from torch.utils.data import DataLoader
from oasis_dataset import OasisMRIDataset

root = os.path.expanduser(r"~\oasis_processed")
split = os.path.expanduser(r"~\oasis_splits\train.txt")

ds = OasisMRIDataset(root, split)
loader = DataLoader(ds, batch_size=2, shuffle=True)

x, y, s = next(iter(loader))
print("Batch shape:", x.shape)
print("Labels:", y)
print("Subjects:", s)
