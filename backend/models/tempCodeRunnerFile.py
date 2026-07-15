import torch
import torch.nn as nn
from torchvision.models import vit_b_16
from torchvision.models import ViT_B_16_Weights


class ViTDetector(nn.Module):

    def __init__(self):

        super(ViTDetector, self).__init__()

        self.model = vit_b_16(
            weights=ViT_B_16_Weights.DEFAULT
        )

        in_features = self.model.heads.head.in_features

        self.model.heads.head = nn.Linear(
            in_features,
            1
        )

    def forward(self, x):

        return self.model(x)