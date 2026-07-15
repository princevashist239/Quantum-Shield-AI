import torch
import torch.nn as nn
from torchvision import models


class EfficientNetDetector(nn.Module):

    def __init__(self):

        super().__init__()

        model = models.efficientnet_b2(
            weights=None
        )

        in_features = model.classifier[1].in_features

        model.classifier = nn.Sequential(

            nn.Dropout(0.4),

            nn.Linear(
                in_features,
                512
            ),

            nn.ReLU(inplace=True),

            nn.Dropout(0.3),

            nn.Linear(
                512,
                1
            )

        )

        self.features = model.features
        self.avgpool = model.avgpool
        self.classifier = model.classifier

    def forward(self, x):

        x = self.features(x)

        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        x = self.classifier(x)

        return x