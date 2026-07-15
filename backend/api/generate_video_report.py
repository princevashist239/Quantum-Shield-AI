import os
import uuid
import shutil

from fastapi import APIRouter, UploadFile, File
from fastapi.responses import FileResponse

from backend.models.video_detector import VideoDetector
from backend.reports.pdf_generator import generate_video_pdf


router = APIRouter()

detector = VideoDetector()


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


@router.post("/generate-video-report")
async def generate_video_report(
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

    unique_id = str(
        uuid.uuid4()
    )

    pdf_path = os.path.join(
        OUTPUT_DIR,
        f"{unique_id}_video_report.pdf"
    )

    generate_video_pdf(
        pdf_path=pdf_path,
        filename=file.filename,
        prediction=result["status"],
        confidence=result["confidence"],
        frames_analyzed=result["frames_analyzed"],
        raw_probability=result["raw_probability"]
    )

    return FileResponse(
        path=pdf_path,
        filename="DeepShield_Video_Report.pdf",
        media_type="application/pdf"
    )