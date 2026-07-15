import os
import cv2
import torch

from PIL import Image

from torchvision import transforms

from backend.models.efficientnet import EfficientNetDetector
from backend.models.vit_detector import ViTImageDetector


# =====================================================
# DEVICE
# =====================================================

DEVICE = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"

)

print(f"\nUsing Device : {DEVICE}")


# =====================================================
# PROJECT ROOT
# =====================================================

PROJECT_ROOT = os.path.abspath(

    os.path.join(

        os.path.dirname(__file__),

        ".."

    )

)

EFFICIENTNET_PATH = os.path.join(

    PROJECT_ROOT,

    "weights",

    "efficientnet_b2_best.pth"

)


# =====================================================
# DEEPSHIELD INFERENCE
# =====================================================

class DeepShieldInference:

    def __init__(self):

        print("\nLoading EfficientNet...")

        self.model = EfficientNetDetector()

        checkpoint = torch.load(

            EFFICIENTNET_PATH,

            map_location=DEVICE

        )

        if isinstance(checkpoint, dict):

            if "model_state_dict" in checkpoint:

                checkpoint = checkpoint["model_state_dict"]

        self.model.load_state_dict(

            checkpoint,

            strict=True

        )

        self.model.to(DEVICE)

        self.model.eval()

        print("✓ EfficientNet Loaded")


        print("\nLoading ViT...")

        self.vit_detector = ViTImageDetector()

        print("✓ ViT Loaded")


        self.transform = transforms.Compose([

            transforms.Resize(

                (224, 224)

            ),

            transforms.ToTensor(),

            transforms.Normalize(

                mean=[0.485, 0.456, 0.406],

                std=[0.229, 0.224, 0.225]

            )

        ])
    # =====================================================
    # IMAGE PREPROCESSING
    # =====================================================

    def preprocess_image(self, image_path):

        if not os.path.exists(image_path):

            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = Image.open(
            image_path
        ).convert("RGB")

        tensor = self.transform(
            image
        )

        tensor = tensor.unsqueeze(0)

        return tensor.to(DEVICE)


    # =====================================================
    # PREDICTION
    # =====================================================

    def predict(self, image_path):

        image_tensor = self.preprocess_image(
            image_path
        )

        with torch.inference_mode():

            efficientnet_logits = self.model(
                image_tensor
            )

            efficientnet_score = torch.sigmoid(
                efficientnet_logits
            ).item()

        cv_image = cv2.imread(
            image_path
        )

        if cv_image is None:

            raise ValueError(
                "Unable to read image using OpenCV."
            )

        vit_score = self.vit_detector.predict(
            cv_image
        )

        # ==========================================
        # WEIGHTED ENSEMBLE
        # ==========================================

        final_score = (

            0.45 * efficientnet_score +

            0.55 * vit_score

        )

        if final_score >= 0.50:

            prediction = "Real"

            confidence = final_score * 100

        else:

            prediction = "Fake"

            confidence = (
                1.0 - final_score
            ) * 100

        result = {

            "prediction": prediction,

            "confidence": round(
                confidence,
                2
            ),

            "raw_probability": round(
                final_score,
                6
            ),

            "efficientnet_score": round(
                efficientnet_score,
                6
            ),

            "vit_score": round(
                vit_score,
                6
            )

        }

        return result
# =====================================================
# LOCAL TEST
# =====================================================

if __name__ == "__main__":

    print("\n======================================")
    print("      DeepShield Inference Test")
    print("======================================")

    TEST_IMAGE = os.path.join(

        PROJECT_ROOT,

        "backend",

        "test.jpg"

    )

    if not os.path.exists(TEST_IMAGE):

        print(f"\nTest image not found:\n{TEST_IMAGE}")

    else:

        detector = DeepShieldInference()

        result = detector.predict(

            TEST_IMAGE

        )

        print("\nPrediction Result\n")

        for key, value in result.items():

            print(f"{key:22}: {value}")

        print("\nInference Completed Successfully.\n")