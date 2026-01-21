import os
import torch
import torch.nn as nn
import torch.nn.functional as F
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
MODEL_PATH = "best_3dcnn.pth"

OUTPUT_DIR = "gradcam_outputs"
MAX_SAMPLES = 5          # number of test subjects to visualize
THRESHOLD = 0.6          # suppress weak activations

CLASS_NAMES = ["CN", "MCI", "AD"]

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
        logits = self.model(x)
        score = logits[:, class_idx]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)
        cam = (weights * self.activations).sum(dim=1)
        cam = F.relu(cam)

        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam[cam < THRESHOLD] = 0

        return cam

# =========================
# HELPERS
# =========================
def find_last_conv3d(model):
    for layer in reversed(list(model.modules())):
        if isinstance(layer, nn.Conv3d):
            return layer
    raise RuntimeError("No Conv3D layer found")

def resize_cam(cam, target_shape):
    factors = [
        target_shape[0] / cam.shape[0],
        target_shape[1] / cam.shape[1],
        target_shape[2] / cam.shape[2],
    ]
    cam = zoom(cam, factors, order=1)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam

def save_views(mri, cam, title, save_path):
    d, h, w = mri.shape
    dz, hy, wx = d // 2, h // 2, w // 2

    slices = [
        (mri[dz], cam[dz], "Axial"),
        (mri[:, hy, :], cam[:, hy, :], "Coronal"),
        (mri[:, :, wx], cam[:, :, wx], "Sagittal"),
    ]

    plt.figure(figsize=(12, 4))
    for i, (m, c, name) in enumerate(slices):
        plt.subplot(1, 3, i + 1)
        plt.imshow(m, cmap="gray")
        plt.imshow(c, cmap="jet", alpha=0.35)
        plt.title(f"{title} – {name}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

# =========================
# MAIN
# =========================
def main():
    dataset = OasisMRIDataset(PROCESSED_ROOT, SPLIT_FILE)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    print(f"Loaded {len(dataset)} MRI volumes")

    model = Small3DCNN().to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    target_layer = find_last_conv3d(model)
    print("Using Grad-CAM layer:", target_layer)

    gradcam = GradCAM3D(model, target_layer)

    for idx, (x, y, subj) in enumerate(loader):
        if idx >= MAX_SAMPLES:
            break

        x = x.to(DEVICE)
        subj_id = subj[0]

        subj_dir = os.path.join(OUTPUT_DIR, subj_id)
        os.makedirs(subj_dir, exist_ok=True)

        mri = nib.load(dataset.samples[idx][0]).get_fdata().astype(np.float32)

        with torch.no_grad():
            logits = model(x)
            pred = logits.argmax(dim=1).item()

        print(f"\nSubject: {subj_id}")
        print(f"True: {CLASS_NAMES[y.item()]}, Pred: {CLASS_NAMES[pred]}")

        for class_idx, class_name in enumerate(CLASS_NAMES):
            cam_small = gradcam.generate(x, class_idx)
            cam = resize_cam(cam_small, mri.shape)

            save_path = os.path.join(subj_dir, f"{class_name}.png")
            save_views(mri, cam, class_name, save_path)

            print(f"  Saved {class_name} Grad-CAM")

    print("\nBatch Grad-CAM generation completed.")

if __name__ == "__main__":
    main()
