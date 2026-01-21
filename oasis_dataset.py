# oasis_dataset.py
import os
import torch
import nibabel as nib
from torch.utils.data import Dataset

LABEL_MAP = {"CN": 0, "MCI": 1, "AD": 2}

class OasisMRIDataset(Dataset):
    def __init__(self, root_dir, split_file=None):
        self.samples = []

        allowed_subjects = None
        if split_file:
            with open(split_file) as f:
                allowed_subjects = set(line.strip() for line in f)

        for cls, label in LABEL_MAP.items():
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.exists(cls_dir):
                continue

            for f in os.listdir(cls_dir):
                if f.endswith("_proc.nii.gz"):
                    subj = f.split("_MR")[0]
                    if allowed_subjects and subj not in allowed_subjects:
                        continue
                    self.samples.append((os.path.join(cls_dir, f), label, subj))

        print(f"Loaded {len(self.samples)} MRI volumes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, subj = self.samples[idx]
        data = nib.load(path).get_fdata().astype("float32")
        data = torch.from_numpy(data).unsqueeze(0)
        return data, label, subj
