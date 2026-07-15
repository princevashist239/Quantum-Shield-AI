import os
import cv2
import torch
import numpy as np

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from backend.models.efficientnet import EfficientNetDetector


class DeepfakeGradCAM:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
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

        print(f"Loading GradCAM model from: {weights_path}")

        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"Model file not found: {weights_path}"
            )

        checkpoint = torch.load(
            weights_path,
            map_location=self.device
        )

        self.model.load_state_dict(checkpoint)

        self.model.to(self.device)
        self.model.eval()

        # Last EfficientNet feature block
        self.target_layers = [
            self.model.features[-1]
        ]

    def preprocess(self, image_path):

        image = cv2.imread(image_path)

        if image is None:
            raise ValueError(
                f"Cannot read image: {image_path}"
            )

        image = cv2.resize(
            image,
            (224, 224)
        )

        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        rgb_float = (
            rgb_image.astype(np.float32) / 255.0
        )

        tensor = torch.tensor(
            rgb_float
        ).permute(
            2, 0, 1
        ).unsqueeze(
            0
        ).float()

        tensor = tensor.to(self.device)

        return rgb_float, tensor

    def generate(
        self,
        image_path,
        output_path
    ):

        rgb_float, input_tensor = self.preprocess(
            image_path
        )

        cam = GradCAM(
            model=self.model,
            target_layers=self.target_layers
        )

        grayscale_cam = cam(
            input_tensor=input_tensor
        )[0]

        visualization = show_cam_on_image(
            rgb_float,
            grayscale_cam,
            use_rgb=True
        )

        os.makedirs(
            os.path.dirname(output_path),
            exist_ok=True
        )

        cv2.imwrite(
            output_path,
            cv2.cvtColor(
                visualization,
                cv2.COLOR_RGB2BGR
            )
        )

        return output_path