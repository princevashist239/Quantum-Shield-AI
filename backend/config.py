import os
from dotenv import load_dotenv

load_dotenv()

SECRET_KEY = os.getenv("SECRET_KEY")

DATABASE_URL = os.getenv("DATABASE_URL")

JWT_ALGORITHM = os.getenv("JWT_ALGORITHM")

TOKEN_EXPIRE_MINUTES = int(
    os.getenv(
        "TOKEN_EXPIRE_MINUTES",
        60
    )
)

MODEL_PATH = os.getenv(
    "MODEL_PATH"
)

UPLOAD_FOLDER = os.getenv(
    "UPLOAD_FOLDER"
)

REPORT_FOLDER = os.getenv(
    "REPORT_FOLDER"
)

BLOCKCHAIN_PROVIDER = os.getenv(
    "BLOCKCHAIN_PROVIDER"
)

SMART_CONTRACT_ADDRESS = os.getenv(
    "SMART_CONTRACT_ADDRESS"
)

CAMERA_INDEX = int(
    os.getenv(
        "CAMERA_INDEX",
        0
    )
)

DEEPFAKE_THRESHOLD = float(
    os.getenv(
        "DEEPFAKE_THRESHOLD",
        0.5
    )
)