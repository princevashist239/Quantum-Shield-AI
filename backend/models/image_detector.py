import os
from unittest import result
import torch
import cv2
import numpy as np

from torchvision import transforms

from backend.models.efficientnet import EfficientNetDetector
from backend.utils.face_extractor import extract_faces
from backend.models.vit_detector import ViTImageDetector

class ImageDetector:

    def __init__(self):

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.model = EfficientNetDetector()

        weights_path = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                "weights",
                "efficientnet_b2_best.pth"
            )
        )

        print(
            f"Loading model from: {weights_path}"
        )

        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"Model file not found: {weights_path}"
            )

        self.model.load_state_dict(
            torch.load(
                weights_path,
                map_location=self.device
            )
        )

        self.model.to(self.device)

        self.model.eval()
        self.vit_detector = ViTImageDetector()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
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

    def predict(self, image):

        faces = extract_faces(image)

        if len(faces) == 0:

            return {
                "status": "No Face Detected",
                "score": 0.0
            }

        highest_score = 0.0

        for face in faces:

            x, y, w, h = face["box"]

            x = max(0, x)
            y = max(0, y)

            face_crop = image[
                y:y + h,
                x:x + w
            ]

            if face_crop.size == 0:
                continue

            tensor = (
                self.transform(face_crop)
                .unsqueeze(0)
                .to(self.device)
            )

            with torch.no_grad():

                output = self.model(tensor)

                probability = (
                    torch.sigmoid(output)
                    .item()
                )

            highest_score = max(
                highest_score,
                probability
            )

        efficientnet_score = highest_score

        vit_score = self.vit_detector.predict(
            image
        )

        final_score = (
            0.45 * efficientnet_score +
            0.55 * vit_score
        )

        result = (
            "REAL"
            if final_score > 0.5
            else "FAKE"
        )

        return {
            "status": result,
            "score": round(
            final_score,
            4
        ),
        "efficientnet_score": round(
            efficientnet_score,
            4
        ),
        "vit_score": round(
            vit_score,
            4
        )
    }
