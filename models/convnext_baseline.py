import torch
import torch.nn as nn
import timm

class ConvNeXtBaseline(nn.Module):
    def __init__(self, num_classes=4, pretrained=True):
        super().__init__()

        self.backbone = timm.create_model(
            "convnext_tiny",
            pretrained=pretrained,
            num_classes=0  # remove classifier
        )

        feature_dim = self.backbone.num_features

        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits
