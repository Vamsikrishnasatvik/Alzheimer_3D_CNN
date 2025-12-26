"""
1_convert_to_nifti.py
"""

import os
import nibabel as nib

# ======================================================
# PATH CONFIGURATION (UPDATED FOR DOWNLOADS FOLDER)
# ======================================================

# If your Downloads folder contains disc1, disc2, ...
RAW_ROOT = os.path.expanduser(r"~\Downloads")

# Output folder (will be created automatically)
OUT_ROOT = os.path.expanduser(r"~\oasis_nifti")

os.makedirs(OUT_ROOT, exist_ok=True)

# ======================================================
# HELPER FUNCTION
# ======================================================

def is_mpr1_scan(filename: str) -> bool:
    """
    Select only mpr-1 anonymized scans
    Example: OAS1_0001_MR1_mpr-1_anon.img
    """
    return filename.lower().endswith("_mpr-1_anon.img")

# ======================================================
# MAIN CONVERSION LOOP
# ======================================================

converted = 0
skipped = 0

print("Scanning RAW OASIS data in:", RAW_ROOT)
print("Saving NIfTI files to:", OUT_ROOT)
print("-" * 60)

for root, dirs, files in os.walk(RAW_ROOT):
    for file in files:
        if is_mpr1_scan(file):
            img_path = os.path.join(root, file)
            hdr_path = img_path.replace(".img", ".hdr")

            if not os.path.exists(hdr_path):
                print(f"[SKIP] Missing HDR file for: {img_path}")
                skipped += 1
                continue

            try:
                img = nib.load(img_path)

                out_name = file.replace(".img", ".nii.gz")
                out_path = os.path.join(OUT_ROOT, out_name)

                nib.save(img, out_path)
                converted += 1

                if converted % 25 == 0:
                    print(f"Converted {converted} scans...")

            except Exception as e:
                print(f"[ERROR] Failed on {img_path}: {e}")
                skipped += 1

print("=" * 60)
print("Conversion completed successfully")
print("Total converted:", converted)
print("Total skipped:", skipped)
print("Output folder:", OUT_ROOT)
