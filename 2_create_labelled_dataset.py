"""
2_create_labelled_dataset.py

FINAL, ROBUST VERSION
Handles hidden Unicode issues in OASIS CSV IDs
"""

import os
import shutil
import pandas as pd
import re

# =========================
# PATHS
# =========================
NIFTI_ROOT = os.path.expanduser(r"~\oasis_nifti")
CSV_PATH = os.path.join(NIFTI_ROOT, "oasis_cross-sectional.csv")

OUT_ROOT = os.path.expanduser(r"~\oasis_dataset")
AD_DIR = os.path.join(OUT_ROOT, "AD")
CN_DIR = os.path.join(OUT_ROOT, "CN")

os.makedirs(AD_DIR, exist_ok=True)
os.makedirs(CN_DIR, exist_ok=True)

# =========================
# LOAD CSV
# =========================
df = pd.read_csv(CSV_PATH)

print("CSV loaded")
print("Total rows:", len(df))

# =========================
# BUILD LABEL MAP (LIST)
# =========================
label_rows = []

for _, row in df.iterrows():
    cdr = row["CDR"]
    if cdr == 0:
        label_rows.append((row["ID"], 0))   # CN
    elif cdr >= 0.5:
        label_rows.append((row["ID"], 1))   # AD

print("Labelled subjects:", len(label_rows))

# =========================
# COPY MRI FILES
# =========================
copied = 0
skipped = 0

for fname in os.listdir(NIFTI_ROOT):
    if not fname.endswith(".nii.gz"):
        continue

    # Extract OAS1_XXXX using regex (SAFE)
    m = re.match(r"(OAS1_\d{4})", fname)
    if not m:
        skipped += 1
        continue

    file_subj_id = m.group(1)

    matched = False
    for csv_id, label in label_rows:
        if str(csv_id).startswith(file_subj_id):
            src = os.path.join(NIFTI_ROOT, fname)
            dst = os.path.join(AD_DIR if label == 1 else CN_DIR, fname)
            shutil.copy2(src, dst)
            copied += 1
            matched = True
            break

    if not matched:
        skipped += 1

print("=" * 50)
print("Dataset creation complete")
print("Copied MRI files:", copied)
print("Skipped MRI files:", skipped)
print("Output folder:", OUT_ROOT)
