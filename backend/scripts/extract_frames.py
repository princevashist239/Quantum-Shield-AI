import cv2
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

# ======================================
# Configuration
# ======================================

FRAMES_PER_VIDEO = 30
MAX_WORKERS = max(1, os.cpu_count() // 2)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "dataset"
OUTPUT_DIR = PROJECT_ROOT / "frames"

VIDEO_EXTENSIONS = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv"
)

# ======================================
# Collect Videos
# ======================================

video_files = []

for ext in VIDEO_EXTENSIONS:
    video_files.extend(DATASET_DIR.rglob(f"*{ext}"))

print(f"\nFound {len(video_files)} videos.\n")

# ======================================
# Extract Frames
# ======================================

def extract(video_path: Path):

    relative = video_path.relative_to(DATASET_DIR)

    output_folder = (
        OUTPUT_DIR /
        relative.parent /
        video_path.stem
    )

    # Resume support
    if output_folder.exists():

        existing = list(
            output_folder.glob("*.jpg")
        )

        if len(existing) >= FRAMES_PER_VIDEO:
            return

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    cap = cv2.VideoCapture(str(video_path))

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:

        cap.release()
        return

    indices = []

    for i in range(FRAMES_PER_VIDEO):

        frame_id = int(
            i * total_frames /
            FRAMES_PER_VIDEO
        )

        indices.append(frame_id)

    saved = 0
    current = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        if current in indices:

            filename = (
                output_folder /
                f"frame_{saved:03d}.jpg"
            )

            cv2.imwrite(
                str(filename),
                frame
            )

            saved += 1

            if saved >= FRAMES_PER_VIDEO:
                break

        current += 1

    cap.release()

# ======================================
# Parallel Processing
# ======================================

with ThreadPoolExecutor(
    max_workers=MAX_WORKERS
) as executor:

    list(
        tqdm(
            executor.map(
                extract,
                video_files
            ),
            total=len(video_files),
            desc="Extracting Frames"
        )
    )

print("\nFrame extraction completed.")