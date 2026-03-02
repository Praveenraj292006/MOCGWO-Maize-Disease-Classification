import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_dynamic_transforms(rotation_limit, brightness_limit):

    return A.Compose([
        A.Resize(224, 224),
        A.Rotate(limit=int(rotation_limit), p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=float(brightness_limit),
            contrast_limit=float(brightness_limit),
            p=0.5
        ),
        A.Normalize(),
        ToTensorV2()
    ])


def get_val_transforms():
    return A.Compose([
        A.Resize(224, 224),
        A.Normalize(),
        ToTensorV2()
    ])