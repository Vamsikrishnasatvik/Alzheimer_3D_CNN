import os
import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.ndimage import zoom

from train_3dcnn import Small3DCNN
from oasis_dataset import OasisMRIDataset
from torch.utils.data import DataLoader

# =========================
# CONFIG
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROCESSED_ROOT = os.path.expanduser(r"~\oasis_processed")
SPLIT_FILE = os.path.expanduser(r"~\oasis_splits\test.txt")
CHECKPOINT_PATH = "best_3dcnn.pth"
OUTPUT_DIR = "gradcam_outputs"
THRESHOLD = 0.6  # remove weak activations

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# GRADCAM CLASS
# =========================
class GradCAM3D:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, x, class_idx):
        self.model.zero_grad()
        out = self.model(x)
        score = out[:, class_idx]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)
        cam = (weights * self.activations).sum(dim=1)
        cam = F.relu(cam)

        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam[cam < THRESHOLD] = 0
        return cam

# =========================
# FIND LAST CONV3D LAYER
# =========================
def find_last_conv3d(model):
    for layer in reversed(list(model.modules())):
        if isinstance(layer, nn.Conv3d):
            return layer
    raise RuntimeError("No Conv3D layer found")

# =========================
# UPSAMPLE CAM TO MRI SIZE
# =========================
def resize_cam_to_mri(cam, mri_shape):
    factors = [
        mri_shape[0] / cam.shape[0],
        mri_shape[1] / cam.shape[1],
        mri_shape[2] / cam.shape[2],
    ]
    cam_resized = zoom(cam, factors, order=1)
    cam_resized = (cam_resized - cam_resized.min()) / (
        cam_resized.max() - cam_resized.min() + 1e-8
    )
    return cam_resized

# =========================
# VISUALIZATION (3 VIEWS)
# =========================
def visualize_views(mri, cam, save_path):
    d, h, w = mri.shape
    dz, hy, wx = d // 2, h // 2, w // 2

    views = [
        (mri[dz, :, :], cam[dz, :, :], "Axial"),
        (mri[:, hy, :], cam[:, hy, :], "Coronal"),
        (mri[:, :, wx], cam[:, :, wx], "Sagittal"),
    ]

    plt.figure(figsize=(12, 4))
    for i, (mri_slice, cam_slice, title) in enumerate(views):
        plt.subplot(1, 3, i + 1)
        plt.imshow(mri_slice, cmap="gray")
        plt.imshow(cam_slice, cmap="jet", alpha=0.35)
        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

# =========================
# MAIN
# =========================
def main():
    test_ds = OasisMRIDataset(PROCESSED_ROOT, SPLIT_FILE)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    print(f"Loaded {len(test_ds)} MRI volumes")

    model = Small3DCNN().to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

    # Support both checkpoint formats
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    target_layer = find_last_conv3d(model)
    print("Using Grad-CAM layer:", target_layer)

    gradcam = GradCAM3D(model, target_layer)

    x, y, subj = next(iter(test_loader))
    x = x.to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1).item()

    cam_small = gradcam.generate(x, pred)

    nii_path = test_ds.samples[0][0]
    mri = nib.load(nii_path).get_fdata().astype(np.float32)

    cam = resize_cam_to_mri(cam_small, mri.shape)

    save_path = os.path.join(OUTPUT_DIR, f"{subj[0]}_gradcam.png")
    visualize_views(mri, cam, save_path)

    print("=" * 40)
    print("Grad-CAM generated successfully")
    print("Subject :", subj[0])
    print("True    :", "AD" if y.item() == 1 else "CN")
    print("Pred    :", "AD" if pred == 1 else "CN")
    print("Saved   :", save_path)

if __name__ == "__main__":
    main()
