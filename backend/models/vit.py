import torch
import torch.nn as nn

from torchvision.models import (
    vit_b_16,
    ViT_B_16_Weights
)


class ViTDetector(nn.Module):

    def __init__(self):

        super().__init__()

        self.model = vit_b_16(
            weights=ViT_B_16_Weights.DEFAULT
        )

        in_features = self.model.heads.head.in_features

        self.model.heads.head = nn.Sequential(

            nn.LayerNorm(in_features),

            nn.Dropout(0.30),

            nn.Linear(
                in_features,
                512
            ),

            nn.GELU(),

            nn.Dropout(0.20),

            nn.Linear(
                512,
                128
            ),

            nn.GELU(),

            nn.Dropout(0.10),

            nn.Linear(
                128,
                1
            )

        )

    def forward(self, x):

        return self.model(x)