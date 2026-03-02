import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
import numpy as np
import time
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from datasets.maize_dataset import MaizeLeafDataset
from augumentations.policies import get_val_transforms
from models.convnext_multitask import ConvNeXtMultiTask

# ---------------- CONFIG ---------------- #
DATA_ROOT = "data/raw/PlantVillage_Maize"
CHECKPOINT_PATH = "checkpoints/best_mocgwo_model.pth"
BATCH_SIZE = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = [
    "Healthy",
    "Cercospora_leaf_spot",
    "Common_rust",
    "Northern_Leaf_Blight"
]

# ---------------- DATA ---------------- #
val_dataset = MaizeLeafDataset(
    root_dir=DATA_ROOT,
    split_file="data/splits/val.txt",
    transform=get_val_transforms()
)

val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ---------------- MODEL ---------------- #
model = ConvNeXtMultiTask(num_classes=4).to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
model.eval()

# ---------------- EVALUATION ---------------- #
all_preds = []
all_labels = []
all_severity_preds = []
all_severity_true = []

start_time = time.time()

with torch.no_grad():
    for images, labels, severity in val_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        severity = severity.to(DEVICE)

        class_logits, severity_pred = model(images)

        _, preds = torch.max(class_logits, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_severity_preds.extend(severity_pred.cpu().numpy())
        all_severity_true.extend(severity.cpu().numpy())

end_time = time.time()

# ---------------- METRICS ---------------- #
accuracy = np.mean(np.array(all_preds) == np.array(all_labels))

mae = np.mean(np.abs(np.array(all_severity_preds) - np.array(all_severity_true)))
rmse = np.sqrt(np.mean((np.array(all_severity_preds) - np.array(all_severity_true))**2))

avg_inference_time = (end_time - start_time) / len(val_dataset)

param_count = sum(p.numel() for p in model.parameters())

print("\n================ FINAL EVALUATION REPORT ================\n")

print(f"Validation Accuracy: {accuracy*100:.2f}%")
print(f"Severity MAE: {mae:.4f}")
print(f"Severity RMSE: {rmse:.4f}")
print(f"Average Inference Time per Image: {avg_inference_time:.6f} sec")
print(f"Total Model Parameters: {param_count:,}")

print("\nClassification Report:\n")
print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))

# ---------------- CONFUSION MATRIX ---------------- #
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
os.makedirs("results", exist_ok=True)
plt.savefig("results/confusion_matrix.png")
plt.show()

print("\nConfusion matrix saved to results/confusion_matrix.png")
print("\n=========================================================\n")