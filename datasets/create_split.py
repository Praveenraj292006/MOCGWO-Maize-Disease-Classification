import os
import random
from sklearn.model_selection import train_test_split

random.seed(42)

DATA_ROOT = "data/raw/PlantVillage_Maize"
SPLIT_DIR = "data/splits"
os.makedirs(SPLIT_DIR, exist_ok=True)

CLASS_NAMES = [
    "Healthy",
    "Cercospora_leaf_spot",
    "Common_rust",
    "Northern_Leaf_Blight"
]

all_samples = []
all_labels = []

for cls in CLASS_NAMES:
    cls_path = os.path.join(DATA_ROOT, cls)
    for img in os.listdir(cls_path):
        full_path = os.path.join(cls, img)  # relative path
        all_samples.append(full_path)
        all_labels.append(cls)

train_files, val_files = train_test_split(
    all_samples,
    test_size=0.2,
    stratify=all_labels,
    random_state=42
)

with open(os.path.join(SPLIT_DIR, "train.txt"), "w") as f:
    for item in train_files:
        f.write(item + "\n")

with open(os.path.join(SPLIT_DIR, "val.txt"), "w") as f:
    for item in val_files:
        f.write(item + "\n")

print("Train/Val split created successfully ✔")
print(f"Train size: {len(train_files)}")
print(f"Val size: {len(val_files)}")
