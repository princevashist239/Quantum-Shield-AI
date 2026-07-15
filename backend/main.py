from fastapi import FastAPI
from backend.database import engine
from backend.database import Base
from backend.models.user import User
from backend.models.report import Report
from backend.models.scan_history import ScanHistory
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api.image_api import router as image_router
from backend.api.video_api import router as video_router
from backend.api.report_api import router as report_router
from backend.api.webcam_api import router as webcam_router
from backend.api.explain_api import router as explain_router
from backend.api.history_api import router as history_router
from backend.api import generate_video_report

app = FastAPI(title="DeepShield AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
import os

OUTPUTS_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "outputs"
)

app.mount(
    "/outputs",
    StaticFiles(directory=OUTPUTS_DIR),
    name="outputs"
)
print("OUTPUTS_DIR =", os.path.abspath(OUTPUTS_DIR))
print("EXISTS =", os.path.exists(OUTPUTS_DIR))

Base.metadata.create_all(bind=engine)


app.include_router(image_router)
app.include_router(video_router)
app.include_router(report_router)
app.include_router(webcam_router)
app.include_router(explain_router)
app.include_router(history_router)
app.include_router(generate_video_report.router)

@app.get("/")
def root():
    return {
        "status": "running",
        "project": "DeepShield AI"
        }



