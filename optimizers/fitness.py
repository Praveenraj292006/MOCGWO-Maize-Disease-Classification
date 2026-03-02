import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.maize_dataset import MaizeLeafDataset
from augumentations.policies import get_dynamic_transforms, get_val_transforms
from models.convnext_multitask import ConvNeXtMultiTask


DATA_ROOT = "data/raw/PlantVillage_Maize"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def evaluate_solution(solution):

    print("Evaluating solution:", solution)

    lr, weight_decay, lambda_, rotation, brightness = solution

    # --------- Data ---------
    train_dataset = MaizeLeafDataset(
        root_dir=DATA_ROOT,
        split_file="data/splits/train.txt",
        transform=get_dynamic_transforms(rotation, brightness)
    )

    val_dataset = MaizeLeafDataset(
        root_dir=DATA_ROOT,
        split_file="data/splits/val.txt",
        transform=get_val_transforms()
    )

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    # --------- Model ---------
    model = ConvNeXtMultiTask(num_classes=4).to(DEVICE)

    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay)
    )

    # --------- Short Training ---------
    EPOCHS = 3

    for _ in range(EPOCHS):
        model.train()
        for images, labels, severity in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            severity = severity.to(DEVICE)

            optimizer.zero_grad()

            class_logits, severity_pred = model(images)

            loss_ce = ce_loss(class_logits, labels)
            loss_mse = mse_loss(severity_pred, severity)

            loss = lambda_ * loss_ce + (1 - lambda_) * loss_mse

            loss.backward()
            optimizer.step()

    # --------- Validation ---------
    model.eval()
    correct = 0
    total = 0
    mae = 0
    start_time = time.time()

    with torch.no_grad():
        for images, labels, severity in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            severity = severity.to(DEVICE)

            class_logits, severity_pred = model(images)

            _, preds = torch.max(class_logits, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            mae += torch.abs(severity_pred - severity).mean().item()

    inference_time = time.time() - start_time

    val_acc = correct / total
    val_mae = mae / len(val_loader)

    # Return objectives (minimize all)
    return [-val_acc, val_mae, inference_time]