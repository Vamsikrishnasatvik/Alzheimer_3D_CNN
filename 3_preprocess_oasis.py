# 3_preprocess_oasis.py
import os
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom

INPUT_ROOT = r"C:\Users\Student\oasis_dataset"
OUTPUT_ROOT = r"C:\Users\Student\oasis_processed"
TARGET_SHAPE = (96, 112, 96)

for cls in ["CN", "MCI", "AD"]:
    os.makedirs(os.path.join(OUTPUT_ROOT, cls), exist_ok=True)

def preprocess_volume(src, dst):
    img = nib.load(src)
    data = img.get_fdata().astype(np.float32)

    # FIX: handle 4D MRI
    if data.ndim == 4:
        data = data[..., 0]

    # resize
    zoom_factors = [t / s for t, s in zip(TARGET_SHAPE, data.shape)]
    data = zoom(data, zoom_factors, order=1)

    # normalize
    mean, std = data.mean(), data.std()
    if std > 0:
        data = (data - mean) / std

    nib.save(nib.Nifti1Image(data, np.eye(4)), dst)

total = 0

for cls in ["CN", "MCI", "AD"]:
    in_dir = os.path.join(INPUT_ROOT, cls)
    out_dir = os.path.join(OUTPUT_ROOT, cls)

    for f in os.listdir(in_dir):
        if f.endswith(".nii.gz"):
            src = os.path.join(in_dir, f)
            dst = os.path.join(out_dir, f.replace(".nii.gz", "_proc.nii.gz"))
            preprocess_volume(src, dst)
            total += 1

print("=" * 50)
print("Preprocessing completed successfully")
print("Total processed volumes:", total)
print("Output folder:", OUTPUT_ROOT)
