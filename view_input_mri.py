import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np

# Path to ONE processed MRI (same one used for Grad-CAM)
mri_path = r"C:\Users\Student\oasis_processed\CN\OAS1_0004_MR1_mpr-1_anon_proc.nii.gz"

# Load MRI
img = nib.load(mri_path)
data = img.get_fdata()

print("MRI shape:", data.shape)

# Take middle slice along Z-axis
slice_idx = data.shape[2] // 2
slice_img = data[:, :, slice_idx]

# Display
plt.imshow(slice_img, cmap="gray")
plt.title("Input MRI (Middle Slice)")
plt.axis("off")
plt.show()
