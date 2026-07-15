# ==========================================================
# Imports
# ==========================================================

from pathlib import Path
from multiprocessing import freeze_support

import csv
import random
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from torchvision import datasets
from torchvision import transforms
from torchvision import models

from tqdm import tqdm

warnings.filterwarnings("ignore")

# ==========================================================
# Configuration
# ==========================================================

IMAGE_SIZE = 260

BATCH_SIZE = 16

EPOCHS = 20

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

NUM_WORKERS = 4

PATIENCE = 5

SEED = 42

RESUME = True

SAVE_BEST_BY = "f1"

# ==========================================================
# Device
# ==========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_DIR = PROJECT_ROOT / "faces" / "train"

VAL_DIR = PROJECT_ROOT / "faces" / "val"

TEST_DIR = PROJECT_ROOT / "faces" / "test"

WEIGHTS_DIR = PROJECT_ROOT / "weights"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

LOG_DIR = PROJECT_ROOT / "logs"

OUTPUT_DIR = PROJECT_ROOT / "outputs"

BEST_MODEL_PATH = WEIGHTS_DIR / "efficientnet_b2_best.pth"

FINAL_MODEL_PATH = WEIGHTS_DIR / "efficientnet_b2_final.pth"

CHECKPOINT_PATH = CHECKPOINT_DIR / "efficientnet_b2_checkpoint.pth"

CSV_FILE = LOG_DIR / "training_metrics.csv"

# ==========================================================
# Create Required Folders
# ==========================================================

WEIGHTS_DIR.mkdir(exist_ok=True)

CHECKPOINT_DIR.mkdir(exist_ok=True)

LOG_DIR.mkdir(exist_ok=True)

OUTPUT_DIR.mkdir(exist_ok=True)
# ==========================================================
# Utility Functions
# ==========================================================

def set_seed(seed=SEED):
    """
    Set random seed for reproducibility.
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True

    torch.backends.cudnn.deterministic = False


# ==========================================================
# Image Transforms
# ==========================================================

def get_transforms():

    train_transform = transforms.Compose([

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomVerticalFlip(p=0.2),

        transforms.RandomRotation(10),

        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),

        transforms.RandomAffine(
            degrees=5,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])

    val_transform = transforms.Compose([

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])

    return train_transform, val_transform


# ==========================================================
# Load Datasets
# ==========================================================

def load_datasets():

    train_transform, val_transform = get_transforms()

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

    if len(train_dataset.classes) != 2:
        raise RuntimeError(
            "Dataset must contain exactly two classes."
        )

    if "fake" not in train_dataset.class_to_idx:
        raise RuntimeError(
            "Missing folder: fake"
        )

    if "real" not in train_dataset.class_to_idx:
        raise RuntimeError(
            "Missing folder: real"
        )

    print("\n" + "=" * 70)

    print("Dataset Information")

    print("=" * 70)

    print("Classes :", train_dataset.classes)

    print("Class Mapping :", train_dataset.class_to_idx)

    print(f"Training Images   : {len(train_dataset)}")

    print(f"Validation Images : {len(val_dataset)}")

    print(f"Testing Images    : {len(test_dataset)}")

    return train_dataset, val_dataset, test_dataset


# ==========================================================
# Calculate Positive Class Weight
# ==========================================================

def calculate_pos_weight(train_dataset):

    targets = np.array(train_dataset.targets)

    class_to_idx = train_dataset.class_to_idx

    fake_count = np.sum(
        targets == class_to_idx["fake"]
    )

    real_count = np.sum(
        targets == class_to_idx["real"]
    )

    print("\nTraining Distribution")

    print(f"Fake : {fake_count}")

    print(f"Real : {real_count}")

    if fake_count == 0 or real_count == 0:
        raise RuntimeError(
            "One class contains zero images."
        )

    pos_weight = torch.tensor(

        [fake_count / real_count],

        dtype=torch.float32,

        device=DEVICE

    )

    print(f"\nPositive Weight : {pos_weight.item():.4f}")

    return pos_weight


# ==========================================================
# Create DataLoaders
# ==========================================================

def create_dataloaders(

    train_dataset,

    val_dataset,

    test_dataset

):

    pin_memory = DEVICE.type == "cuda"

    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        num_workers=NUM_WORKERS,

        pin_memory=pin_memory,

        persistent_workers=(NUM_WORKERS > 0),

        drop_last=True

    )

    val_loader = DataLoader(

        val_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=NUM_WORKERS,

        pin_memory=pin_memory,

        persistent_workers=(NUM_WORKERS > 0)

    )

    test_loader = DataLoader(

        test_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=NUM_WORKERS,

        pin_memory=pin_memory,

        persistent_workers=(NUM_WORKERS > 0)

    )

    print("\nDataLoaders Created Successfully")

    print(f"Train Batches : {len(train_loader)}")

    print(f"Val Batches   : {len(val_loader)}")

    print(f"Test Batches  : {len(test_loader)}")

    return (

        train_loader,

        val_loader,

        test_loader

    )
# ==========================================================
# Build EfficientNet-B2 Model
# ==========================================================

def build_model():

    print("\nLoading EfficientNet-B2...")

    weights = models.EfficientNet_B2_Weights.DEFAULT

    model = models.efficientnet_b2(
        weights=weights
    )

    in_features = model.classifier[1].in_features

    model.classifier = nn.Sequential(

        nn.Dropout(0.4),

        nn.Linear(
            in_features,
            512
        ),

        nn.ReLU(inplace=True),

        nn.Dropout(0.3),

        nn.Linear(
            512,
            1
        )

    )

    model = model.to(DEVICE)

    print("✓ EfficientNet-B2 Loaded Successfully")

    return model


# ==========================================================
# Build Loss Function
# ==========================================================

def build_loss_function(pos_weight):

    criterion = nn.BCEWithLogitsLoss(

        pos_weight=pos_weight

    )

    return criterion


# ==========================================================
# Build Optimizer
# ==========================================================

def build_optimizer(model):

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY

    )

    return optimizer


# ==========================================================
# Build Learning Rate Scheduler
# ==========================================================

def build_scheduler(optimizer):

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(

        optimizer,

        T_max=EPOCHS,

        eta_min=1e-6

    )

    return scheduler


# ==========================================================
# Build AMP GradScaler
# ==========================================================

def build_scaler():

    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=(DEVICE.type == "cuda")

    )

    return scaler


# ==========================================================
# TensorBoard
# ==========================================================

def create_tensorboard():

    writer = SummaryWriter(

        LOG_DIR

    )

    return writer


# ==========================================================
# CSV Logger
# ==========================================================

def initialize_csv():

    if CSV_FILE.exists():

        return

    with open(

        CSV_FILE,

        "w",

        newline=""

    ) as f:

        writer = csv.writer(f)

        writer.writerow([

            "Epoch",

            "TrainLoss",

            "ValidationLoss",

            "TrainAccuracy",

            "ValidationAccuracy",

            "TrainPrecision",

            "ValidationPrecision",

            "TrainRecall",

            "ValidationRecall",

            "TrainF1",

            "ValidationF1",

            "TrainAUC",

            "ValidationAUC",

            "LearningRate"

        ])


# ==========================================================
# Initialize Training State
# ==========================================================

def initialize_training_state():

    history = {

        "train_loss": [],

        "val_loss": [],

        "train_accuracy": [],

        "val_accuracy": [],

        "train_precision": [],

        "val_precision": [],

        "train_recall": [],

        "val_recall": [],

        "train_f1": [],

        "val_f1": [],

        "train_auc": [],

        "val_auc": []

    }

    state = {

        "start_epoch": 0,

        "best_accuracy": 0.0,

        "best_precision": 0.0,

        "best_recall": 0.0,

        "best_f1": 0.0,

        "best_auc": 0.0,

        "best_loss": float("inf"),

        "epochs_without_improvement": 0

    }

    return history, state


# ==========================================================
# GPU Monitor
# ==========================================================

def gpu_status():

    if DEVICE.type != "cuda":

        return

    allocated = torch.cuda.memory_allocated() / 1024**3

    reserved = torch.cuda.memory_reserved() / 1024**3

    peak = torch.cuda.max_memory_allocated() / 1024**3

    print("\nGPU Memory")

    print(f"Allocated : {allocated:.2f} GB")

    print(f"Reserved  : {reserved:.2f} GB")

    print(f"Peak      : {peak:.2f} GB")


# ==========================================================
# Reset Peak GPU Memory
# ==========================================================

def reset_gpu_peak():

    if DEVICE.type == "cuda":

        torch.cuda.reset_peak_memory_stats()
# ==========================================================
# Calculate Metrics
# ==========================================================

def calculate_metrics(labels, predictions, probabilities):

    metrics = {}

    metrics["accuracy"] = accuracy_score(
        labels,
        predictions
    )

    metrics["precision"] = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    metrics["recall"] = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    metrics["f1"] = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    try:

        metrics["auc"] = roc_auc_score(
            labels,
            probabilities
        )

    except ValueError:

        metrics["auc"] = 0.0

    return metrics


# ==========================================================
# TensorBoard Logging
# ==========================================================

def log_tensorboard(

    writer,

    epoch,

    train_loss,

    val_loss,

    train_metrics,

    val_metrics,

    learning_rate

):

    writer.add_scalar(
        "Loss/Train",
        train_loss,
        epoch
    )

    writer.add_scalar(
        "Loss/Validation",
        val_loss,
        epoch
    )

    for metric in [

        "accuracy",

        "precision",

        "recall",

        "f1",

        "auc"

    ]:

        writer.add_scalar(

            f"{metric.capitalize()}/Train",

            train_metrics[metric],

            epoch

        )

        writer.add_scalar(

            f"{metric.capitalize()}/Validation",

            val_metrics[metric],

            epoch

        )

    writer.add_scalar(

        "LearningRate",

        learning_rate,

        epoch

    )


# ==========================================================
# CSV Logger
# ==========================================================

def save_csv(

    epoch,

    train_loss,

    val_loss,

    train_metrics,

    val_metrics,

    learning_rate

):

    with open(

        CSV_FILE,

        "a",

        newline=""

    ) as f:

        writer = csv.writer(f)

        writer.writerow([

            epoch + 1,

            train_loss,

            val_loss,

            train_metrics["accuracy"],

            val_metrics["accuracy"],

            train_metrics["precision"],

            val_metrics["precision"],

            train_metrics["recall"],

            val_metrics["recall"],

            train_metrics["f1"],

            val_metrics["f1"],

            train_metrics["auc"],

            val_metrics["auc"],

            learning_rate

        ])


# ==========================================================
# Save Confusion Matrix
# ==========================================================

def save_confusion_matrix(

    labels,

    predictions,

    class_names,

    epoch

):

    cm = confusion_matrix(

        labels,

        predictions

    )

    disp = ConfusionMatrixDisplay(

        confusion_matrix=cm,

        display_labels=class_names

    )

    fig, ax = plt.subplots(

        figsize=(6, 6)

    )

    disp.plot(

        cmap="Blues",

        colorbar=False,

        ax=ax

    )

    plt.title(

        f"Confusion Matrix - Epoch {epoch+1}"

    )

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR /

        f"confusion_matrix_epoch_{epoch+1}.png",

        dpi=300

    )

    plt.close(fig)


# ==========================================================
# Save Training Curves
# ==========================================================

def save_training_curves(history):

    graphs = [

        ("Loss", "train_loss", "val_loss"),

        ("Accuracy", "train_accuracy", "val_accuracy"),

        ("Precision", "train_precision", "val_precision"),

        ("Recall", "train_recall", "val_recall"),

        ("F1 Score", "train_f1", "val_f1"),

        ("ROC AUC", "train_auc", "val_auc")

    ]

    epochs = range(

        1,

        len(history["train_loss"]) + 1

    )

    for title, train_key, val_key in graphs:

        plt.figure(

            figsize=(8,5)

        )

        plt.plot(

            epochs,

            history[train_key],

            label="Train"

        )

        plt.plot(

            epochs,

            history[val_key],

            label="Validation"

        )

        plt.xlabel("Epoch")

        plt.ylabel(title)

        plt.title(title)

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        filename = title.lower().replace(" ", "_")

        plt.savefig(

            OUTPUT_DIR /

            f"{filename}.png",

            dpi=300

        )

        plt.close()


# ==========================================================
# Console Epoch Summary
# ==========================================================

def print_epoch_summary(

    epoch,

    train_loss,

    val_loss,

    train_metrics,

    val_metrics,

    epoch_time

):

    print("\n" + "=" * 70)

    print(f"Epoch {epoch+1}/{EPOCHS}")

    print("=" * 70)

    print(f"Train Loss : {train_loss:.4f}")

    print(f"Val Loss   : {val_loss:.4f}")

    print()

    print(f"Train Accuracy : {train_metrics['accuracy']:.4f}")

    print(f"Val Accuracy   : {val_metrics['accuracy']:.4f}")

    print()

    print(f"Train F1 : {train_metrics['f1']:.4f}")

    print(f"Val F1   : {val_metrics['f1']:.4f}")

    print()

    print(f"Train AUC : {train_metrics['auc']:.4f}")

    print(f"Val AUC   : {val_metrics['auc']:.4f}")

    print()

    print(f"Epoch Time : {epoch_time:.2f} sec")

    print("=" * 70)
# ==========================================================
# Train One Epoch
# ==========================================================

def train_one_epoch(

    model,

    train_loader,

    criterion,

    optimizer,

    scaler

):

    model.train()

    running_loss = 0.0

    labels_list = []
    predictions_list = []
    probabilities_list = []

    progress_bar = tqdm(

        train_loader,

        desc="Training",

        leave=False

    )

    autocast_device = "cuda" if DEVICE.type == "cuda" else "cpu"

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

        with torch.amp.autocast(

            device_type=autocast_device,

            enabled=(DEVICE.type == "cuda")

        ):

            outputs = model(images)

            loss = criterion(

                outputs,

                labels

            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        running_loss += loss.item()

        probabilities = torch.sigmoid(outputs)

        predictions = (

            probabilities >= 0.5

        ).float()

        labels_list.extend(

            labels.cpu().numpy().flatten()

        )

        predictions_list.extend(

            predictions.cpu().numpy().flatten()

        )

        probabilities_list.extend(

            probabilities.detach().cpu().numpy().flatten()

        )

        progress_bar.set_postfix(

            Loss=f"{loss.item():.4f}"

        )

    average_loss = running_loss / len(train_loader)

    metrics = calculate_metrics(

        np.array(labels_list),

        np.array(predictions_list),

        np.array(probabilities_list)

    )

    return (

        average_loss,

        metrics

    )


# ==========================================================
# Validation
# ==========================================================

def validate_one_epoch(

    model,

    val_loader,

    criterion,

    class_names,

    epoch

):

    model.eval()

    running_loss = 0.0

    labels_list = []
    predictions_list = []
    probabilities_list = []

    autocast_device = "cuda" if DEVICE.type == "cuda" else "cpu"

    with torch.no_grad():

        progress_bar = tqdm(

            val_loader,

            desc="Validation",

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

            with torch.amp.autocast(

                device_type=autocast_device,

                enabled=(DEVICE.type == "cuda")

            ):

                outputs = model(images)

                loss = criterion(

                    outputs,

                    labels

                )

            running_loss += loss.item()

            probabilities = torch.sigmoid(outputs)

            predictions = (

                probabilities >= 0.5

            ).float()

            labels_list.extend(

                labels.cpu().numpy().flatten()

            )

            predictions_list.extend(

                predictions.cpu().numpy().flatten()

            )

            probabilities_list.extend(

                probabilities.cpu().numpy().flatten()

            )

    average_loss = running_loss / len(val_loader)

    metrics = calculate_metrics(

        np.array(labels_list),

        np.array(predictions_list),

        np.array(probabilities_list)

    )

    save_confusion_matrix(

        np.array(labels_list),

        np.array(predictions_list),

        class_names,

        epoch

    )

    return (

        average_loss,

        metrics

    )


# ==========================================================
# Test Evaluation
# ==========================================================

def evaluate_model(

    model,

    test_loader

):

    model.eval()

    labels_list = []
    predictions_list = []
    probabilities_list = []

    with torch.no_grad():

        for images, labels in tqdm(

            test_loader,

            desc="Testing",

            leave=False

        ):

            images = images.to(DEVICE)

            labels = labels.float().unsqueeze(1).to(DEVICE)

            outputs = model(images)

            probabilities = torch.sigmoid(outputs)

            predictions = (

                probabilities >= 0.5

            ).float()

            labels_list.extend(

                labels.cpu().numpy().flatten()

            )

            predictions_list.extend(

                predictions.cpu().numpy().flatten()

            )

            probabilities_list.extend(

                probabilities.cpu().numpy().flatten()

            )

    metrics = calculate_metrics(

        np.array(labels_list),

        np.array(predictions_list),

        np.array(probabilities_list)

    )

    return metrics
# ==========================================================
# Main Training Function
# ==========================================================

def main():

    print("\n" + "=" * 70)
    print("DeepShield AI - EfficientNet-B2 Trainer")
    print("=" * 70)

    set_seed()

    print(f"\nDevice : {DEVICE}")

    # ------------------------------------------------------
    # Dataset
    # ------------------------------------------------------

    train_dataset, val_dataset, test_dataset = load_datasets()

    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset,
        val_dataset,
        test_dataset
    )

    pos_weight = calculate_pos_weight(train_dataset)

    # ------------------------------------------------------
    # Model
    # ------------------------------------------------------

    model = build_model()

    criterion = build_loss_function(pos_weight)

    optimizer = build_optimizer(model)

    scheduler = build_scheduler(optimizer)

    scaler = build_scaler()

    writer = create_tensorboard()

    initialize_csv()

    history, state = initialize_training_state()

    # ------------------------------------------------------
    # Resume Training
    # ------------------------------------------------------

    if RESUME and CHECKPOINT_PATH.exists():

        print("\nLoading checkpoint...")

        checkpoint = torch.load(
            CHECKPOINT_PATH,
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

        state["start_epoch"] = checkpoint["epoch"] + 1

        state["best_accuracy"] = checkpoint.get(
            "best_accuracy",
            0.0
        )

        state["best_precision"] = checkpoint.get(
            "best_precision",
            0.0
        )

        state["best_recall"] = checkpoint.get(
            "best_recall",
            0.0
        )

        state["best_f1"] = checkpoint.get(
            "best_f1",
            0.0
        )

        state["best_auc"] = checkpoint.get(
            "best_auc",
            0.0
        )

        state["best_loss"] = checkpoint.get(
            "best_loss",
            float("inf")
        )

        state["epochs_without_improvement"] = checkpoint.get(
            "epochs_without_improvement",
            0
        )

        print(f"Resuming from Epoch {state['start_epoch']}")

    else:

        print("\nStarting Fresh Training...")

    # ------------------------------------------------------
    # Epoch Loop
    # ------------------------------------------------------

    for epoch in range(state["start_epoch"], EPOCHS):

        reset_gpu_peak()

        start_time = time.time()

        train_loss, train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler
        )

        val_loss, val_metrics = validate_one_epoch(
            model,
            val_loader,
            criterion,
            train_dataset.classes,
            epoch
        )

        scheduler.step()

        # ---------------- History ----------------

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_accuracy"].append(val_metrics["accuracy"])

        history["train_precision"].append(train_metrics["precision"])
        history["val_precision"].append(val_metrics["precision"])

        history["train_recall"].append(train_metrics["recall"])
        history["val_recall"].append(val_metrics["recall"])

        history["train_f1"].append(train_metrics["f1"])
        history["val_f1"].append(val_metrics["f1"])

        history["train_auc"].append(train_metrics["auc"])
        history["val_auc"].append(val_metrics["auc"])

        # ---------------- Logging ----------------

        log_tensorboard(
            writer,
            epoch,
            train_loss,
            val_loss,
            train_metrics,
            val_metrics,
            optimizer.param_groups[0]["lr"]
        )

        save_csv(
            epoch,
            train_loss,
            val_loss,
            train_metrics,
            val_metrics,
            optimizer.param_groups[0]["lr"]
        )

        # ---------------- Best Model ----------------

        improved = False

        if SAVE_BEST_BY.lower() == "f1":

            if val_metrics["f1"] > state["best_f1"]:
                improved = True

        else:

            if val_metrics["accuracy"] > state["best_accuracy"]:
                improved = True

        if improved:

            state["best_accuracy"] = val_metrics["accuracy"]
            state["best_precision"] = val_metrics["precision"]
            state["best_recall"] = val_metrics["recall"]
            state["best_f1"] = val_metrics["f1"]
            state["best_auc"] = val_metrics["auc"]
            state["best_loss"] = val_loss

            state["epochs_without_improvement"] = 0

            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH
            )

            print("\n✓ Best model updated.")

        else:

            state["epochs_without_improvement"] += 1

        # ---------------- Checkpoint ----------------

        torch.save({

            "epoch": epoch,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "scheduler_state_dict": scheduler.state_dict(),

            "scaler_state_dict": scaler.state_dict(),

            "best_accuracy": state["best_accuracy"],

            "best_precision": state["best_precision"],

            "best_recall": state["best_recall"],

            "best_f1": state["best_f1"],

            "best_auc": state["best_auc"],

            "best_loss": state["best_loss"],

            "epochs_without_improvement":
                state["epochs_without_improvement"]

        }, CHECKPOINT_PATH)

        epoch_time = time.time() - start_time

        print_epoch_summary(
            epoch,
            train_loss,
            val_loss,
            train_metrics,
            val_metrics,
            epoch_time
        )

        gpu_status()

        # ---------------- Early Stopping ----------------

        if state["epochs_without_improvement"] >= PATIENCE:

            print("\nEarly stopping activated.")

            break

    # ------------------------------------------------------
    # Save Final Model
    # ------------------------------------------------------

    torch.save(
        model.state_dict(),
        FINAL_MODEL_PATH
    )

    save_training_curves(history)

    writer.close()

    # ------------------------------------------------------
    # Test Evaluation
    # ------------------------------------------------------

    print("\nEvaluating Test Dataset...")

    test_metrics = evaluate_model(
        model,
        test_loader
    )

    print("\nFinal Test Results")

    print("=" * 70)

    print(f"Accuracy : {test_metrics['accuracy']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall   : {test_metrics['recall']:.4f}")
    print(f"F1 Score : {test_metrics['f1']:.4f}")
    print(f"ROC AUC  : {test_metrics['auc']:.4f}")

    print("=" * 70)

    print("\nTraining Completed Successfully.")


# ==========================================================
# Entry Point
# ==========================================================

if __name__ == "__main__":

    freeze_support()

    main()