import os
import sys
import random
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from tqdm.auto import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

import matplotlib.pyplot as plt

# ==========================================================
# PROJECT ROOT
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.append(str(PROJECT_ROOT))

from backend.models.vit import ViTDetector

# ==========================================================
# CONFIGURATION
# ==========================================================

BATCH_SIZE = 8

IMAGE_SIZE = 224

EPOCHS = 20

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

NUM_WORKERS = 4

PATIENCE = 5

FREEZE_EPOCHS = 3

SEED = 42

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

torch.backends.cudnn.benchmark = True

torch.backends.cudnn.enabled = True

print(f"\nUsing Device : {DEVICE}")

# ==========================================================
# RANDOM SEED
# ==========================================================

def seed_everything(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

seed_everything(SEED)

# ==========================================================
# PATHS
# ==========================================================

FACES_DIR = PROJECT_ROOT / "faces"

TRAIN_DIR = FACES_DIR / "train"

VAL_DIR = FACES_DIR / "val"

TEST_DIR = FACES_DIR / "test"

WEIGHTS_DIR = PROJECT_ROOT / "weights"

LOG_DIR = PROJECT_ROOT / "logs"

OUTPUT_DIR = PROJECT_ROOT / "outputs"

WEIGHTS_DIR.mkdir(exist_ok=True)

LOG_DIR.mkdir(exist_ok=True)

OUTPUT_DIR.mkdir(exist_ok=True)

BEST_MODEL_PATH = WEIGHTS_DIR / "vit_best.pth"

LAST_MODEL_PATH = WEIGHTS_DIR / "vit_last.pth"

CSV_LOG = LOG_DIR / "training_log.csv"

# ==========================================================
# TRAIN TRANSFORM
# ==========================================================

train_transform = transforms.Compose([

    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.80, 1.00)
    ),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.05
    ),

    transforms.RandomGrayscale(
        p=0.05
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    ),

    transforms.RandomErasing(
        p=0.20
    )

])

# ==========================================================
# VALIDATION TRANSFORM
# ==========================================================

val_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )

])

# ==========================================================
# DATASET
# ==========================================================

def build_datasets():

    train_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        VAL_DIR,
        transform=val_transform
    )

    test_dataset = datasets.ImageFolder(
        TEST_DIR,
        transform=val_transform
    )

    return (
        train_dataset,
        val_dataset,
        test_dataset
    )

# ==========================================================
# DATALOADER
# ==========================================================

def build_dataloaders(
    train_dataset,
    val_dataset,
    test_dataset
):

    loader_kwargs = dict(

        batch_size=BATCH_SIZE,

        num_workers=NUM_WORKERS,

        pin_memory=True

    )

    if NUM_WORKERS > 0:

        loader_kwargs["persistent_workers"] = True

        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(

        train_dataset,

        shuffle=True,

        drop_last=True,

        **loader_kwargs

    )

    val_loader = DataLoader(

        val_dataset,

        shuffle=False,

        **loader_kwargs

    )

    test_loader = DataLoader(

        test_dataset,

        shuffle=False,

        **loader_kwargs

    )

    return (

        train_loader,

        val_loader,

        test_loader

    )

# ==========================================================
# MAIN
# ==========================================================

def main():

    print("\nLoading Dataset...\n")

    train_dataset, val_dataset, test_dataset = build_datasets()

    train_loader, val_loader, test_loader = build_dataloaders(

        train_dataset,

        val_dataset,

        test_dataset

    )

    print(f"Classes : {train_dataset.classes}")

    print(f"Train : {len(train_dataset)}")

    print(f"Validation : {len(val_dataset)}")

    print(f"Test : {len(test_dataset)}")

    print("\nDataset Ready")
    # ==========================================================
    # MODEL
    # ==========================================================

    print("\nInitializing ViT...\n")

    model = ViTDetector().to(DEVICE)

    # ==========================================================
    # FREEZE BACKBONE
    # ==========================================================

    for param in model.model.parameters():
        param.requires_grad = False

    for param in model.model.heads.parameters():
        param.requires_grad = True

    print("✓ Backbone Frozen")
    print("✓ Training Classification Head Only")

    # ==========================================================
    # CLASS WEIGHTS
    # ==========================================================

    labels = train_dataset.targets

    fake_count = sum(labels)

    real_count = len(labels) - fake_count

    print(f"\nReal Images : {real_count}")
    print(f"Fake Images : {fake_count}")

    pos_weight = torch.tensor(
        [real_count / fake_count],
        dtype=torch.float32,
        device=DEVICE
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    # ==========================================================
    # OPTIMIZER
    # ==========================================================

    optimizer = optim.AdamW(

        model.model.heads.parameters(),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY,

        betas=(0.9, 0.999)

    )

    # ==========================================================
    # WARMUP + COSINE LR
    # ==========================================================

    warmup_scheduler = optim.lr_scheduler.LinearLR(

        optimizer,

        start_factor=0.1,

        end_factor=1.0,

        total_iters=FREEZE_EPOCHS

    )

    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(

        optimizer,

        T_max=EPOCHS - FREEZE_EPOCHS,

        eta_min=1e-6

    )

    scheduler = optim.lr_scheduler.SequentialLR(

        optimizer,

        schedulers=[
            warmup_scheduler,
            cosine_scheduler
        ],

        milestones=[
            FREEZE_EPOCHS
        ]

    )

    # ==========================================================
    # AMP
    # ==========================================================

    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=torch.cuda.is_available()

    )

    # ==========================================================
    # CHECKPOINT VARIABLES
    # ==========================================================

    best_accuracy = 0.0

    start_epoch = 0

    patience_counter = 0

    backbone_unfrozen = False

    # ==========================================================
    # TRAINING HISTORY
    # ==========================================================

    history = {

        "epoch": [],

        "train_loss": [],

        "val_loss": [],

        "accuracy": [],

        "precision": [],

        "recall": [],

        "f1": [],

        "auc": []

    }

    # ==========================================================
    # RESUME CHECKPOINT
    # ==========================================================

    if LAST_MODEL_PATH.exists():

        checkpoint = torch.load(

            LAST_MODEL_PATH,

            map_location=DEVICE

        )

        model.load_state_dict(

            checkpoint["model_state_dict"]

        )

        optimizer.load_state_dict(

            checkpoint["optimizer_state_dict"]

        )

        scheduler.load_state_dict(

            checkpoint["scheduler_state_dict"]

        )

        scaler.load_state_dict(

            checkpoint["scaler_state_dict"]

        )

        start_epoch = checkpoint["epoch"] + 1

        best_accuracy = checkpoint["best_accuracy"]

        print("\n✓ Resumed Previous Training")

        print(f"Starting From Epoch {start_epoch + 1}")

    else:

        print("\nNo Previous Checkpoint Found")

        print("Starting Fresh Training")
    # ==========================================================
    # TRAINING LOOP
    # ==========================================================

    for epoch in range(start_epoch, EPOCHS):

        print("\n" + "=" * 60)

        print(f"Epoch {epoch + 1}/{EPOCHS}")

        print("=" * 60)

        # ==============================================
        # PROGRESSIVE UNFREEZE
        # ==============================================

        if epoch == FREEZE_EPOCHS and not backbone_unfrozen:

            print("\nUnfreezing ViT Backbone...")

            for param in model.model.parameters():

                param.requires_grad = True

            optimizer = optim.AdamW(

                model.parameters(),

                lr=LEARNING_RATE / 10,

                weight_decay=WEIGHT_DECAY,

                betas=(0.9, 0.999)

            )

            scheduler = optim.lr_scheduler.CosineAnnealingLR(

                optimizer,

                T_max=EPOCHS - epoch,

                eta_min=1e-6

            )

            backbone_unfrozen = True

            print("✓ Full Model Training Enabled")

        # ==============================================
        # TRAIN
        # ==============================================

        model.train()

        running_loss = 0.0

        progress_bar = tqdm(

            train_loader,

            desc=f"Epoch {epoch + 1}",

            leave=False

        )

        for images, labels in progress_bar:

            images = images.to(

                DEVICE,

                non_blocking=True

            )

            labels = labels.float().unsqueeze(1).to(

                DEVICE,

                non_blocking=True

            )

            optimizer.zero_grad(

                set_to_none=True

            )

            with torch.autocast(

                device_type="cuda",

                enabled=torch.cuda.is_available()

            ):

                outputs = model(images)

                loss = criterion(

                    outputs,

                    labels

                )

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                max_norm=1.0

            )

            scaler.step(optimizer)

            scaler.update()

            running_loss += loss.item()

            progress_bar.set_postfix(

                loss=f"{loss.item():.4f}"

            )

        scheduler.step()

        train_loss = running_loss / len(train_loader)

        # ==============================================
        # VALIDATION
        # ==============================================

        model.eval()

        val_loss = 0.0

        predictions = []

        probabilities = []

        targets = []

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(

                    DEVICE,

                    non_blocking=True

                )

                labels_gpu = labels.float().unsqueeze(1).to(

                    DEVICE,

                    non_blocking=True

                )

                with torch.autocast(

                    device_type="cuda",

                    enabled=torch.cuda.is_available()

                ):

                    outputs = model(images)

                    loss = criterion(

                        outputs,

                        labels_gpu

                    )

                probs = torch.sigmoid(

                    outputs

                )

                preds = (

                    probs >= 0.5

                ).int()

                val_loss += loss.item()

                probabilities.extend(

                    probs.cpu().numpy().flatten()

                )

                predictions.extend(

                    preds.cpu().numpy().flatten()

                )

                targets.extend(

                    labels.numpy()

                )

        val_loss /= len(val_loader)

        accuracy = accuracy_score(

            targets,

            predictions

        )

        precision = precision_score(

            targets,

            predictions,

            zero_division=0

        )

        recall = recall_score(

            targets,

            predictions,

            zero_division=0

        )

        f1 = f1_score(

            targets,

            predictions,

            zero_division=0

        )

        auc = roc_auc_score(

            targets,

            probabilities

        )

        history["epoch"].append(epoch + 1)

        history["train_loss"].append(train_loss)

        history["val_loss"].append(val_loss)

        history["accuracy"].append(accuracy)

        history["precision"].append(precision)

        history["recall"].append(recall)

        history["f1"].append(f1)

        history["auc"].append(auc)

        print(f"\nTrain Loss : {train_loss:.4f}")

        print(f"Val Loss   : {val_loss:.4f}")

        print(f"Accuracy   : {accuracy:.4f}")

        print(f"Precision  : {precision:.4f}")

        print(f"Recall     : {recall:.4f}")

        print(f"F1 Score   : {f1:.4f}")

        print(f"ROC AUC    : {auc:.4f}")
        # ==========================================================
        # SAVE BEST MODEL
        # ==========================================================

        if accuracy > best_accuracy:

            best_accuracy = accuracy

            patience_counter = 0

            torch.save({

                "epoch": epoch,

                "model_state_dict": model.state_dict(),

                "optimizer_state_dict": optimizer.state_dict(),

                "scheduler_state_dict": scheduler.state_dict(),

                "scaler_state_dict": scaler.state_dict(),

                "best_accuracy": best_accuracy

            }, BEST_MODEL_PATH)

            print("\n✓ Best Model Saved")

        else:

            patience_counter += 1

        # ==========================================================
        # SAVE LAST CHECKPOINT
        # ==========================================================

        torch.save({

            "epoch": epoch,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "scheduler_state_dict": scheduler.state_dict(),

            "scaler_state_dict": scaler.state_dict(),

            "best_accuracy": best_accuracy

        }, LAST_MODEL_PATH)

        # ==========================================================
        # EARLY STOPPING
        # ==========================================================

        if patience_counter >= PATIENCE:

            print("\nEarly Stopping Triggered")

            break

    # ==========================================================
    # SAVE TRAINING HISTORY
    # ==========================================================

    history_df = pd.DataFrame(history)

    history_df.to_csv(

        CSV_LOG,

        index=False

    )

    # ==========================================================
    # LOSS GRAPH
    # ==========================================================

    plt.figure(figsize=(10,5))

    plt.plot(

        history["train_loss"],

        label="Train Loss"

    )

    plt.plot(

        history["val_loss"],

        label="Validation Loss"

    )

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "loss_curve.png"

    )

    plt.close()

    # ==========================================================
    # ACCURACY GRAPH
    # ==========================================================

    plt.figure(figsize=(10,5))

    plt.plot(

        history["accuracy"],

        label="Validation Accuracy"

    )

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR / "accuracy_curve.png"

    )

    plt.close()

    # ==========================================================
    # LOAD BEST MODEL
    # ==========================================================

    print("\nLoading Best Model...\n")

    checkpoint = torch.load(

        BEST_MODEL_PATH,

        map_location=DEVICE

    )

    model.load_state_dict(

        checkpoint["model_state_dict"]

    )

    model.eval()

    predictions = []

    probabilities = []

    targets = []

    with torch.no_grad():

        for images, labels in tqdm(

            test_loader,

            desc="Testing"

        ):

            images = images.to(

                DEVICE,

                non_blocking=True

            )

            outputs = model(images)

            probs = torch.sigmoid(outputs)

            preds = (

                probs >= 0.5

            ).int()

            predictions.extend(

                preds.cpu().numpy().flatten()

            )

            probabilities.extend(

                probs.cpu().numpy().flatten()

            )

            targets.extend(

                labels.numpy()

            )

    accuracy = accuracy_score(

        targets,

        predictions

    )

    precision = precision_score(

        targets,

        predictions,

        zero_division=0

    )

    recall = recall_score(

        targets,

        predictions,

        zero_division=0

    )

    f1 = f1_score(

        targets,

        predictions,

        zero_division=0

    )

    auc = roc_auc_score(

        targets,

        probabilities

    )

    cm = confusion_matrix(

        targets,

        predictions

    )

    print("\n==============================")

    print("FINAL TEST RESULTS")

    print("==============================")

    print(f"Accuracy  : {accuracy:.4f}")

    print(f"Precision : {precision:.4f}")

    print(f"Recall    : {recall:.4f}")

    print(f"F1 Score  : {f1:.4f}")

    print(f"ROC AUC   : {auc:.4f}")

    print("\nConfusion Matrix")

    print(cm)

    print("\nTraining Finished Successfully")
    
if __name__ == "__main__":

    multiprocessing.freeze_support()

    main()