import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from datasets.maize_dataset import MaizeLeafDataset
from augumentations.policies import get_train_transforms, get_val_transforms
from models.convnext_baseline import ConvNeXtBaseline

# ---------------- CONFIG ---------------- #
DATA_ROOT = "data/raw/PlantVillage_Maize"
BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-4
NUM_CLASSES = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- DATA ---------------- #
train_dataset = MaizeLeafDataset(
    root_dir=DATA_ROOT,
    split_file="data/splits/train.txt",
    transform=get_train_transforms()
)

val_dataset = MaizeLeafDataset(
    root_dir=DATA_ROOT,
    split_file="data/splits/val.txt",
    transform=get_val_transforms()
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ---------------- MODEL ---------------- #
model = ConvNeXtBaseline(num_classes=NUM_CLASSES).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []

# ---------------- TRAIN ---------------- #
for epoch in range(EPOCHS):

    # ---- TRAINING ---- #
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}]")

    for images, labels, _ in loop:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        loop.set_postfix(
            loss=running_loss / (total / BATCH_SIZE),
            acc=100 * correct / total
        )

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total

    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_acc)

    # ---- VALIDATION ---- #
    model.eval()
    val_running_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels, _ in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_running_loss += loss.item()
            _, preds = torch.max(outputs, 1)

            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_running_loss / len(val_loader)
    val_acc = 100 * val_correct / val_total

    val_losses.append(val_loss)
    val_accuracies.append(val_acc)

    print(
        f"Epoch {epoch+1}: "
        f"Train Acc = {epoch_acc:.2f}% | "
        f"Val Acc = {val_acc:.2f}%"
    )

# ---------------- SAVE MODEL ---------------- #
os.makedirs("results", exist_ok=True)
torch.save(model.state_dict(), "results/convnext_baseline.pth")
print("Baseline model saved ✔")

# ---------------- PLOT CURVES ---------------- #
epochs = range(1, EPOCHS + 1)

plt.figure(figsize=(12, 5))

# Loss Curve
plt.subplot(1, 2, 1)
plt.plot(epochs, train_losses, marker='o', label="Train")
plt.plot(epochs, val_losses, marker='o', label="Validation")
plt.title("Loss Curves")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

# Accuracy Curve
plt.subplot(1, 2, 2)
plt.plot(epochs, train_accuracies, marker='o', label="Train")
plt.plot(epochs, val_accuracies, marker='o', label="Validation")
plt.title("Accuracy Curves")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("results/convnext_baseline_training_curves.png")
plt.show()
