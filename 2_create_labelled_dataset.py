"""
2_create_labelled_dataset.py
Create CN / MCI / AD dataset using OASIS CSV and converted NIfTI files
"""

import os
import shutil
import pandas as pd

# ========================
# PATH CONFIG
# ========================
NIFTI_ROOT = os.path.expanduser(r"~\oasis_nifti")
CSV_PATH = r"C:\Users\Student\oasis_nifti\oasis_cross-sectional.csv"
OUTPUT_ROOT = os.path.expanduser(r"~\oasis_dataset")

# ========================
# SETUP OUTPUT DIRS
# ========================
for cls in ["CN", "MCI", "AD"]:
    os.makedirs(os.path.join(OUTPUT_ROOT, cls), exist_ok=True)

# ========================
# LOAD CSV
# ========================
df = pd.read_csv(CSV_PATH)
print("CSV loaded")
print("Total rows:", len(df))

copied = 0
skipped = 0
labelled = 0

# ========================
# PROCESS SUBJECTS
# ========================
for _, row in df.iterrows():
    subj_id = row["ID"]
    cdr = row["CDR"]

    if cdr == 0:
        label = "CN"
    elif cdr == 0.5:
        label = "MCI"
    elif cdr >= 1:
        label = "AD"
    else:
        continue

    labelled += 1

    # find matching nifti file
    matched = False
    for f in os.listdir(NIFTI_ROOT):
        if f.startswith(subj_id) and f.endswith(".nii.gz"):
            src = os.path.join(NIFTI_ROOT, f)
            dst = os.path.join(OUTPUT_ROOT, label, f)
            shutil.copy2(src, dst)
            copied += 1
            matched = True
            break

    if not matched:
        skipped += 1

# ========================
# SUMMARY
# ========================
print("=" * 50)
print("Dataset creation complete")
print("Labelled subjects:", labelled)
print("Copied MRI files:", copied)
print("Skipped MRI files:", skipped)
print("Output folder:", OUTPUT_ROOT)
