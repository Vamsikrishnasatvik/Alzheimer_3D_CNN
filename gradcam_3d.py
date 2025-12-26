"""
3D Grad-CAM for Alzheimer MRI classification
Final stable version (Windows + PyTorch safe)
"""

import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from train_3dcnn import Small3DCNN
from oasis_dataset import OasisMRIDataset
from scipy.ndimage import zoom

# =========================
# CONFIG
# =========================
DATA_ROOT = os.path.expanduser(r"~\oasis_processed")
SPLIT_FILE = os.path.expanduser(r"~\oasis_splits\test.txt")
MODEL_PATH = "best_3dcnn.pth"
OUT_DIR = "gradcam_outputs"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUT_DIR, exist_ok=True)


# =========================
# FIND LAST CONV3D LAYER
# =========================
def get_last_conv3d(model):
    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv3d):
            last_conv = module
    if last_conv is None:
        raise RuntimeError("No Conv3D layer found")
    return last_conv


# =========================
# GRAD-CAM CLASS
# =========================
class GradCAM3D:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate(self, x, class_idx):
        self.model.zero_grad()
        output = self.model(x)
        score = output[:, class_idx]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)
        cam = (weights * self.activations).sum(dim=1)
        cam = torch.relu(cam)

        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


# =========================
# VISUALIZATION
# =========================
def overlay_and_save(mri_3d, cam_3d, save_path):
    # Resize CAM to MRI shape
    zoom_factors = (
        mri_3d.shape[0] / cam_3d.shape[0],
        mri_3d.shape[1] / cam_3d.shape[1],
        mri_3d.shape[2] / cam_3d.shape[2],
    )
    cam_resized = zoom(cam_3d, zoom_factors, order=1)

    # Mid axial slice
    slice_idx = mri_3d.shape[2] // 2

    plt.figure(figsize=(5, 5))
    plt.imshow(mri_3d[:, :, slice_idx], cmap="gray")
    plt.imshow(cam_resized[:, :, slice_idx], cmap="jet", alpha=0.5)
    plt.axis("off")
    plt.title("3D Grad-CAM (Axial Slice)")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()



# =========================
# MAIN
# =========================
def main():
    test_ds = OasisMRIDataset(DATA_ROOT, SPLIT_FILE)
    print(f"Loaded {len(test_ds)} MRI volumes")

    model = Small3DCNN().to(DEVICE)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    target_layer = get_last_conv3d(model)
    print("Using Grad-CAM layer:", target_layer)

    cam_generator = GradCAM3D(model, target_layer)

    x, label, subject = test_ds[0]
    x = x.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = torch.argmax(model(x), dim=1).item()

    # ✅ FIXED: keep MRI as full 3D volume
    mri = x.squeeze().cpu().numpy()   # (96,112,96)

    cam = cam_generator.generate(x, pred)

    save_path = os.path.join(OUT_DIR, f"{subject}_gradcam.png")
    overlay_and_save(mri, cam, save_path)

    print("======================================")
    print("Grad-CAM generated successfully")
    print("Subject :", subject)
    print("True    :", label)
    print("Pred    :", pred)
    print("Saved   :", save_path)
    print("======================================")


if __name__ == "__main__":
    main()
