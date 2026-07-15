# test_vit.py

import torch
from backend.models.vit import ViTDetector

model = ViTDetector()

weights = torch.load(
    "weights/vit_best.pth",
    map_location="cpu"
)

model.load_state_dict(weights)

print("ViT Loaded Successfully")