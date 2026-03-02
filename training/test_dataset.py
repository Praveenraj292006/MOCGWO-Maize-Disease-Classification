import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from datasets.maize_dataset import MaizeLeafDataset
from augumentations.policies import get_train_transforms
from torch.utils.data import DataLoader

dataset = MaizeLeafDataset(
    root_dir="data/raw/PlantVillage_Maize",
    transform=get_train_transforms()
)

loader = DataLoader(dataset, batch_size=4, shuffle=True)

for images, labels, severity in loader:
    print(images.shape)
    print(labels)
    print(severity)
    break
