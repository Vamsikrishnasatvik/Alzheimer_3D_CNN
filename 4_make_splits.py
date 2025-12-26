"""
4_make_splits.py
Create train / val / test splits (subject-level)
"""

import os
import re
import random

# =========================
# PATHS
# =========================
PROCESSED_ROOT = os.path.expanduser(r"~\oasis_processed")
SPLIT_DIR = os.path.expanduser(r"~\oasis_splits")

os.makedirs(SPLIT_DIR, exist_ok=True)

# =========================
# COLLECT SUBJECT IDS
# =========================
subject_ids = set()

for label in ["AD", "CN"]:
    folder = os.path.join(PROCESSED_ROOT, label)
    for fname in os.listdir(folder):
        if fname.endswith("_proc.nii.gz"):
            m = re.match(r"(OAS1_\d{4})", fname)
            if m:
                subject_ids.add(m.group(1))

subject_ids = sorted(list(subject_ids))
print("Total unique subjects:", len(subject_ids))

# =========================
# SHUFFLE & SPLIT
# =========================
random.seed(42)
random.shuffle(subject_ids)

n = len(subject_ids)
train_end = int(0.70 * n)
val_end = int(0.85 * n)

train_ids = subject_ids[:train_end]
val_ids = subject_ids[train_end:val_end]
test_ids = subject_ids[val_end:]

# =========================
# SAVE SPLITS
# =========================
def save_list(lst, path):
    with open(path, "w") as f:
        for s in lst:
            f.write(s + "\n")

save_list(train_ids, os.path.join(SPLIT_DIR, "train.txt"))
save_list(val_ids, os.path.join(SPLIT_DIR, "val.txt"))
save_list(test_ids, os.path.join(SPLIT_DIR, "test.txt"))

print("=" * 50)
print("Split completed")
print("Train subjects:", len(train_ids))
print("Validation subjects:", len(val_ids))
print("Test subjects:", len(test_ids))
print("Saved to:", SPLIT_DIR)
