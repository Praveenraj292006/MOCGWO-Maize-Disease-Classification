import torch
import torch.nn as nn
import timm


class ConvNeXtViTHybrid(nn.Module):
    def __init__(self, num_classes=4, pretrained=True, vit_layers=2):
        super().__init__()

        # ---------------- ConvNeXt Backbone ---------------- #
        self.backbone = timm.create_model(
            "convnext_tiny",
            pretrained=pretrained,
            num_classes=0
        )

        feature_dim = self.backbone.num_features  # 768 for convnext_tiny

        # ---------------- Projection to Transformer Dim ---------------- #
        self.projection = nn.Linear(feature_dim, feature_dim)

        # ---------------- Lightweight Transformer ---------------- #
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=8,
            dim_feedforward=feature_dim * 4,
            dropout=0.1,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=vit_layers
        )

        # ---------------- Multi-Task Heads ---------------- #
        self.classifier = nn.Linear(feature_dim, num_classes)

        self.regressor = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):

        # ConvNeXt feature extraction
        features = self.backbone(x)  # (B, C)

        # Convert to token format (B, 1, C)
        tokens = features.unsqueeze(1)

        tokens = self.projection(tokens)

        # Transformer refinement
        refined = self.transformer(tokens)

        refined = refined.squeeze(1)  # (B, C)

        # Heads
        class_logits = self.classifier(refined)
        severity = self.regressor(refined)

        return class_logits, severity.squeeze(1)
