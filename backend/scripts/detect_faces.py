import os
import cv2
from pathlib import Path
from mtcnn import MTCNN
from tqdm import tqdm

# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FRAMES_DIR = PROJECT_ROOT / "frames"
FACES_DIR = PROJECT_ROOT / "faces"

FACE_SIZE = 224

print(f"Frames Folder : {FRAMES_DIR}")
print(f"Faces Folder  : {FACES_DIR}")

# ==========================================
# CHECK FOLDER
# ==========================================

if not FRAMES_DIR.exists():
    raise FileNotFoundError(
        f"\nFrames folder not found:\n{FRAMES_DIR}"
    )

FACES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ==========================================
# LOAD DETECTOR
# ==========================================

detector = MTCNN()

# ==========================================
# FIND ALL IMAGES
# ==========================================

frame_files = []

for root, _, files in os.walk(FRAMES_DIR):

    for file in files:

        if file.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):

            frame_files.append(
                Path(root) / file
            )

print(f"\nTotal Frames Found : {len(frame_files)}\n")

# ==========================================
# PROCESS IMAGES
# ==========================================

for image_path in tqdm(frame_files):

    try:

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        faces = detector.detect_faces(rgb)

        if len(faces) == 0:
            continue

        largest = max(
            faces,
            key=lambda x:
            x["box"][2] * x["box"][3]
        )

        x, y, w, h = largest["box"]

        x = max(0, x)
        y = max(0, y)

        face = image[
            y:y+h,
            x:x+w
        ]

        if face.size == 0:
            continue

        face = cv2.resize(
            face,
            (FACE_SIZE, FACE_SIZE)
        )

        relative = image_path.relative_to(
            FRAMES_DIR
        )

        save_path = FACES_DIR / relative

        save_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cv2.imwrite(
            str(save_path),
            face
        )

    except Exception:
        continue

print("\n=================================")
print("FACE EXTRACTION COMPLETED")
print(f"Faces saved to:\n{FACES_DIR}")
print("=================================")