import random
import shutil
from pathlib import Path

# ==========================
# Configuration
# ==========================

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

random.seed(42)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DATASET = PROJECT_ROOT / "dataset_raw"

OUTPUT_DATASET = PROJECT_ROOT / "dataset"

VIDEO_EXTENSIONS = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv"
)

# ==========================
# Helpers
# ==========================

def get_videos(folder):

    videos = []

    for ext in VIDEO_EXTENSIONS:
        videos.extend(folder.rglob(f"*{ext}"))

    return videos


def split_list(items):

    random.shuffle(items)

    total = len(items)

    train_end = int(total * TRAIN_RATIO)
    val_end = int(total * (TRAIN_RATIO + VAL_RATIO))

    return (
        items[:train_end],
        items[train_end:val_end],
        items[val_end:]
    )


def copy_files(files, destination):

    destination.mkdir(parents=True, exist_ok=True)

    for file in files:

        shutil.copy2(
            file,
            destination / file.name
        )


# ==========================
# Main
# ==========================

print("Preparing dataset...")

classes = [
    "real",
    "fake"
]

for cls in classes:

    source = SOURCE_DATASET / cls

    if not source.exists():

        print(f"Skipping {cls}")
        continue

    videos = get_videos(source)

    print(f"{cls}: {len(videos)} videos")

    train, val, test = split_list(videos)

    copy_files(
        train,
        OUTPUT_DATASET / "train" / cls
    )

    copy_files(
        val,
        OUTPUT_DATASET / "val" / cls
    )

    copy_files(
        test,
        OUTPUT_DATASET / "test" / cls
    )

print("\nDataset split completed.")