from fastapi import APIRouter
from fastapi import UploadFile
from fastapi import File

import cv2
import numpy as np
import os
import uuid

from datetime import datetime

from backend.models.image_detector import ImageDetector
from backend.explainable_ai.gradcam import DeepfakeGradCAM

from backend.api.history_api import history


router = APIRouter()

detector = ImageDetector()
gradcam = DeepfakeGradCAM()


PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        ".."
    )
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


@router.post("/explain-image")
async def explain_image(
    file: UploadFile = File(...)
):

    image_bytes = await file.read()

    image_array = np.frombuffer(
        image_bytes,
        np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:

        return {
            "status": "error",
            "message": "Invalid image"
        }

    prediction = detector.predict(
        image
    )

    unique_id = str(
        uuid.uuid4()
    )

    image_filename = (
        f"{unique_id}.jpg"
    )

    heatmap_filename = (
        f"{unique_id}_heatmap.jpg"
    )

    image_path = os.path.join(
        OUTPUT_DIR,
        image_filename
    )

    heatmap_path = os.path.join(
        OUTPUT_DIR,
        heatmap_filename
    )

    cv2.imwrite(
        image_path,
        image
    )

    gradcam.generate(
        image_path,
        heatmap_path
    )

    history.append(
        {
            "timestamp": str(datetime.now()),
            "prediction": prediction["status"],
            "score": prediction["score"],
            "image": f"/outputs/{image_filename}",
            "heatmap": f"/outputs/{heatmap_filename}"
        }
    )

    return {

        "status":
        prediction["status"],

        "score":
        prediction["score"],

        "image":
        f"/outputs/{image_filename}",

        "heatmap":
        f"/outputs/{heatmap_filename}"
    }