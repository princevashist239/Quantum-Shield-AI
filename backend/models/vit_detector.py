import os

import cv2
import torch

from PIL import Image
from torchvision import transforms

from backend.models.vit import ViTDetector


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        ".."
    )
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "weights",
    "vit_best.pth"
)


class ViTImageDetector:

    def __init__(self):

        self.model = ViTDetector()

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

            self.model.load_state_dict(
                checkpoint["model_state_dict"]
            )

        else:

            self.model.load_state_dict(
                checkpoint
            )

        self.model.to(DEVICE)

        self.model.eval()

        self.transform = transforms.Compose([

            transforms.Resize(
                (224, 224)
            ),

            transforms.ToTensor(),

            transforms.Normalize(

                mean=[
                    0.485,
                    0.456,
                    0.406
                ],

                std=[
                    0.229,
                    0.224,
                    0.225
                ]

            )

        ])

    def preprocess(self, image):

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        pil = Image.fromarray(rgb)

        tensor = self.transform(
            pil
        )

        tensor = tensor.unsqueeze(0)

        return tensor.to(DEVICE)

    def predict(self, image):

        tensor = self.preprocess(image)

        with torch.no_grad():

            output = self.model(tensor)

            probability = torch.sigmoid(
                output
            ).item()

        return probability