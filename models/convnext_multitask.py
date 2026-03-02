import torch
import torch.nn as nn
import timm

class ConvNeXtMultiTask(nn.Module):
    def __init__(self, num_classes=4, pretrained=True):
        super().__init__()

        self.backbone = timm.create_model(
            "convnext_tiny",
            pretrained=pretrained,
            num_classes=0
        )

        feature_dim = self.backbone.num_features

        # Classification head
        self.classifier = nn.Linear(feature_dim, num_classes)

        # Severity regression head
        self.regressor = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        features = self.backbone(x)

        class_logits = self.classifier(features)
        severity = self.regressor(features)

        return class_logits, severity.squeeze(1)
