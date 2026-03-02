import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from datasets.maize_dataset import MaizeLeafDataset
from augumentations.policies import get_dynamic_transforms, get_val_transforms
from models.convnext_multitask import ConvNeXtMultiTask

# ---------------- BEST PARAMETERS ---------------- #
LR = 7.745e-05
WEIGHT_DECAY = 1e-06
LAMBDA = 0.882
ROTATION = 5
BRIGHTNESS = 0.5

# ---------------- CONFIG ---------------- #
DATA_ROOT = "data/raw/PlantVillage_Maize"
BATCH_SIZE = 16
EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- DATA ---------------- #
train_dataset = MaizeLeafDataset(
    root_dir=DATA_ROOT,
    split_file="data/splits/train.txt",
    transform=get_dynamic_transforms(ROTATION, BRIGHTNESS)
)

val_dataset = MaizeLeafDataset(
    root_dir=DATA_ROOT,
    split_file="data/splits/val.txt",
    transform=get_val_transforms()
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ---------------- MODEL ---------------- #
model = ConvNeXtMultiTask(num_classes=4).to(DEVICE)

ce_loss = nn.CrossEntropyLoss()
mse_loss = nn.MSELoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

# ---------------- TRACKING ---------------- #
best_val_acc = 0.0
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("results", exist_ok=True)

train_acc_list = []
val_acc_list = []
train_mae_list = []
val_mae_list = []

print("\n🚀 Starting Full Retraining with Best MOCGWO Parameters\n")

# ---------------- TRAIN LOOP ---------------- #
for epoch in range(EPOCHS):

    model.train()
    correct = 0
    total = 0
    mae_running = 0

    train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")

    for images, labels, severity in train_bar:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        severity = severity.to(DEVICE)

        optimizer.zero_grad()

        class_logits, severity_pred = model(images)

        loss_ce = ce_loss(class_logits, labels)
        loss_mse = mse_loss(severity_pred, severity)

        loss = LAMBDA * loss_ce + (1 - LAMBDA) * loss_mse

        loss.backward()
        optimizer.step()

        _, preds = torch.max(class_logits, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        mae_running += torch.abs(severity_pred - severity).mean().item()

        train_bar.set_postfix(acc=100*correct/total)

    train_acc = 100 * correct / total
    train_mae = mae_running / len(train_loader)

    train_acc_list.append(train_acc)
    train_mae_list.append(train_mae)

    # ---------------- VALIDATION ---------------- #
    model.eval()
    val_correct = 0
    val_total = 0
    val_mae_running = 0

    val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]")

    with torch.no_grad():
        for images, labels, severity in val_bar:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            severity = severity.to(DEVICE)

            class_logits, severity_pred = model(images)

            _, preds = torch.max(class_logits, 1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

            val_mae_running += torch.abs(severity_pred - severity).mean().item()

            val_bar.set_postfix(acc=100*val_correct/val_total)

    val_acc = 100 * val_correct / val_total
    val_mae = val_mae_running / len(val_loader)

    val_acc_list.append(val_acc)
    val_mae_list.append(val_mae)

    print(
        f"\nEpoch {epoch+1}: "
        f"Train Acc={train_acc:.2f}% | Val Acc={val_acc:.2f}% | "
        f"Train MAE={train_mae:.4f} | Val MAE={val_mae:.4f}\n"
    )

    # ---------------- SAVE BEST CHECKPOINT ---------------- #
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "checkpoints/best_mocgwo_model.pth")
        print("✅ Best model saved!")

# ---------------- SAVE FINAL MODEL ---------------- #
torch.save(model.state_dict(), "checkpoints/last_mocgwo_model.pth")
print("\n🏁 Training Completed!")
print(f"Best Validation Accuracy: {best_val_acc:.2f}%")

# ---------------- PLOT ---------------- #
epochs = range(1, EPOCHS+1)

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(epochs, train_acc_list, label="Train")
plt.plot(epochs, val_acc_list, label="Val")
plt.title("Accuracy")
plt.legend()
plt.grid(True)

plt.subplot(1,2,2)
plt.plot(epochs, train_mae_list, label="Train")
plt.plot(epochs, val_mae_list, label="Val")
plt.title("MAE")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("results/mocgwo_retraining_curves.png")
plt.show()