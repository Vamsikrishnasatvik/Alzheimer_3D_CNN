import os
import re
import torch
import nibabel as nib
import numpy as np
from torch.utils.data import Dataset


class OasisMRIDataset(Dataset):
    """
    Loads preprocessed OASIS MRI volumes for 3D CNN
    """

    def __init__(self, processed_root, split_file):
        self.samples = []

        with open(split_file, "r") as f:
            subjects = set(line.strip() for line in f)

        for label, y in [("CN", 0), ("AD", 1)]:
            folder = os.path.join(processed_root, label)
            for fname in os.listdir(folder):
                if not fname.endswith("_proc.nii.gz"):
                    continue

                m = re.match(r"(OAS1_\d{4})", fname)
                if m and m.group(1) in subjects:
                    self.samples.append(
                        (os.path.join(folder, fname), y, m.group(1))
                    )

        print(f"Loaded {len(self.samples)} MRI volumes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, subject = self.samples[idx]

        img = nib.load(path).get_fdata().astype(np.float32)
        img = np.nan_to_num(img)

        img = torch.from_numpy(img).unsqueeze(0)  # (1, D, H, W)
        label = torch.tensor(label, dtype=torch.long)

        return img, label, subject
