from fastapi import APIRouter
from fastapi import UploadFile
from fastapi import File

import os
import uuid

from backend.inference import DeepShieldInference


router = APIRouter()

detector = DeepShieldInference()

UPLOAD_DIR = "uploads"

os.makedirs(
    UPLOAD_DIR,
    exist_ok=True
)


@router.post("/detect-image")
async def detect_image(
    file: UploadFile = File(...)
):

    filename = (
        str(uuid.uuid4())
        + "_"
        + file.filename
    )

    file_path = os.path.join(
        UPLOAD_DIR,
        filename
    )

    with open(
        file_path,
        "wb"
    ) as buffer:

        contents = await file.read()

        buffer.write(
            contents
        )

    result = detector.predict(
        file_path
    )

    return result