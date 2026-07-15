import os
import uuid

import cv2
import numpy as np

from fastapi import APIRouter
from fastapi import UploadFile
from fastapi import File
from fastapi.responses import FileResponse

from backend.models.image_detector import ImageDetector
from backend.explainable_ai.gradcam import DeepfakeGradCAM
from backend.reports.pdf_generator import generate_pdf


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


@router.post("/generate-report")
async def generate_report(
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

    image_path = os.path.join(
        OUTPUT_DIR,
        f"{unique_id}.jpg"
    )

    heatmap_path = os.path.join(
        OUTPUT_DIR,
        f"{unique_id}_heatmap.jpg"
    )

    pdf_path = os.path.join(
        OUTPUT_DIR,
        f"{unique_id}_report.pdf"
    )

    cv2.imwrite(
        image_path,
        image
    )

    gradcam.generate(
        image_path,
        heatmap_path
    )

    generate_pdf(
        pdf_path=pdf_path,
        image_path=image_path,
        heatmap_path=heatmap_path,
        prediction=prediction["status"],
        score=prediction["score"]
    )

    return FileResponse(
        path=pdf_path,
        filename="DeepShield_Report.pdf",
        media_type="application/pdf"
    )