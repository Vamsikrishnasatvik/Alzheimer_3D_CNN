"""
3_preprocess_oasis.py
Robust preprocessing for OASIS MRI (handles 3D & 4D safely)
"""

import os
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom

# ========================
# CONFIG
# ========================
INPUT_ROOT = os.path.expanduser(r"~\oasis_dataset")
OUTPUT_ROOT = os.path.expanduser(r"~\oasis_processed")
TARGET_SHAPE = (96, 112, 96)

os.makedirs(os.path.join(OUTPUT_ROOT, "AD"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_ROOT, "CN"), exist_ok=True)

# ========================
# PREPROCESS FUNCTION
# ========================
def preprocess_volume(nifti_path, out_path):
    img = nib.load(nifti_path)
    data = img.get_fdata().astype(np.float32)

    # ---- FIX: handle 4D volumes ----
    if data.ndim == 4:
        data = data[..., 0]   # drop channel dim

    if data.ndim != 3:
        raise ValueError(f"Unexpected data shape {data.shape} in {nifti_path}")

    # resize
    zoom_factors = [t / s for t, s in zip(TARGET_SHAPE, data.shape)]
    data = zoom(data, zoom_factors, order=1)

    # normalize (z-score)
    mean = data.mean()
    std = data.std()
    if std > 0:
        data = (data - mean) / std

    out_img = nib.Nifti1Image(data, np.eye(4))
    nib.save(out_img, out_path)

# ========================
# RUN
# ========================
total = 0

for label in ["AD", "CN"]:
    in_dir = os.path.join(INPUT_ROOT, label)
    out_dir = os.path.join(OUTPUT_ROOT, label)

    for fname in os.listdir(in_dir):
        if not fname.endswith(".nii.gz"):
            continue

        src = os.path.join(in_dir, fname)
        dst = os.path.join(out_dir, fname.replace(".nii.gz", "_proc.nii.gz"))

        preprocess_volume(src, dst)
        total += 1

print("=" * 50)
print("Preprocessing completed successfully")
print("Total processed volumes:", total)
print("Output folder:", OUTPUT_ROOT)
