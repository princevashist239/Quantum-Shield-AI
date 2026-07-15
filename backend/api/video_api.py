from fastapi import APIRouter, UploadFile, File

import shutil
import os

from backend.models.video_detector import VideoDetector

router = APIRouter()

detector = VideoDetector()


@router.post("/detect-video")
async def detect_video(
    file: UploadFile = File(...)
):

    os.makedirs(
        "temp",
        exist_ok=True
    )

    temp_path = os.path.join(
        "temp",
        file.filename
    )

    with open(
        temp_path,
        "wb"
    ) as buffer:

        shutil.copyfileobj(
            file.file,
            buffer
        )

    result = detector.predict(
        temp_path
    )

    if os.path.exists(temp_path):
        os.remove(temp_path)

    return result