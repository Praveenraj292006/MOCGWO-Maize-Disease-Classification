import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from datasets.maize_dataset import MaizeLeafDataset
from augumentations.policies import get_val_transforms
from models.convnext_multitask import ConvNeXtMultiTask

# ---------------- CONFIG ---------------- #
DATA_ROOT = "data/raw/PlantVillage_Maize"
CHECKPOINT_PATH = "checkpoints/best_mocgwo_model.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_IMAGES = 8

CLASS_NAMES = [
    "Healthy",
    "Cercospora_leaf_spot",
    "Common_rust",
    "Northern_Leaf_Blight"
]

# ---------------- DATA ---------------- #
dataset = MaizeLeafDataset(
    root_dir=DATA_ROOT,
    split_file="data/splits/val.txt",
    transform=get_val_transforms()
)

loader = DataLoader(dataset, batch_size=1, shuffle=True)

# ---------------- MODEL ---------------- #
model = ConvNeXtMultiTask(num_classes=4).to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
model.eval()

# ---------------- VISUALIZATION ---------------- #
fig = plt.figure(figsize=(16, 8))

count = 0

with torch.no_grad():
    for images, labels, severity in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        severity = severity.to(DEVICE)

        class_logits, severity_pred = model(images)
        _, preds = torch.max(class_logits, 1)

        img = images[0].cpu().permute(1, 2, 0).numpy()
        img = (img - img.min()) / (img.max() - img.min())

        true_class = CLASS_NAMES[labels.item()]
        pred_class = CLASS_NAMES[preds.item()]

        true_sev = severity.item()
        pred_sev = severity_pred.item()

        ax = fig.add_subplot(2, 4, count + 1)
        ax.imshow(img)
        ax.set_title(
            f"T: {true_class}\n"
            f"P: {pred_class}\n"
            f"S_true: {true_sev:.2f} | S_pred: {pred_sev:.2f}",
            fontsize=9
        )
        ax.axis("off")

        count += 1
        if count == NUM_IMAGES:
            break

os.makedirs("results", exist_ok=True)
plt.tight_layout()
plt.savefig("results/sample_predictions.png")
plt.show()

print("\nSample predictions saved to results/sample_predictions.png\n")