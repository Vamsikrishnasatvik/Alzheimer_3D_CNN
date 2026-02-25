import numpy as np
import os

OUTPUT_DIR = "outputs"

# =========================
# TRAINING CURVES → TXT
# =========================
train_npz = os.path.join(OUTPUT_DIR, "train_curves.npz")
train_txt = os.path.join(OUTPUT_DIR, "train_curves.txt")

train = np.load(train_npz)

with open(train_txt, "w") as f:
    f.write("==== TRAINING CURVES ====\n\n")
    f.write(f"Keys: {train.files}\n\n")

    for key in train.files:
        f.write(f"{key}:\n")
        f.write(np.array2string(train[key], precision=4))
        f.write("\n\n")

print(f"✅ Saved: {train_txt}")

# =========================
# METRICS → TXT
# =========================
metrics_npz = os.path.join(OUTPUT_DIR, "metrics.npz")
metrics_txt = os.path.join(OUTPUT_DIR, "metrics.txt")

metrics = np.load(metrics_npz)

with open(metrics_txt, "w") as f:
    f.write("==== EVALUATION METRICS ====\n\n")
    f.write(f"Keys: {metrics.files}\n\n")

    for key in metrics.files:
        f.write(f"{key}:\n")

        if key == "y_probs":
            f.write("Softmax probabilities (per scan):\n")

        f.write(np.array2string(metrics[key], precision=4))
        f.write("\n\n")

print(f"✅ Saved: {metrics_txt}")
