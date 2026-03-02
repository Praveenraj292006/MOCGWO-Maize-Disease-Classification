import os
import cv2
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

CLASS_NAMES = [
    "Healthy",
    "Cercospora_leaf_spot",
    "Common_rust",
    "Northern_Leaf_Blight"
]

SEVERITY_MAP = {
    "Healthy": 0.0,
    "Cercospora_leaf_spot": 0.6,
    "Common_rust": 0.5,
    "Northern_Leaf_Blight": 0.7
}

class MaizeLeafDataset(Dataset):
    def __init__(self, root_dir, split_file=None, transform=None):
        self.samples = []
        self.transform = transform

        if split_file:
            with open(split_file, "r") as f:
                file_list = f.read().splitlines()

            for item in file_list:
                cls_name = item.split(os.sep)[0]
                img_path = os.path.join(root_dir, item)
                self.samples.append((
                    img_path,
                    CLASS_NAMES.index(cls_name),
                    SEVERITY_MAP[cls_name]
                ))


    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, severity = self.samples[idx]

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image=image)["image"]

        return image, torch.tensor(label), torch.tensor(severity, dtype=torch.float32)
