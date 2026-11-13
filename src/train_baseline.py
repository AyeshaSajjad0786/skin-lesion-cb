"""Phase 2 (Person B): ResNet-50 baseline.

- ResNet-50 (ImageNet weights), last layer -> 8 outputs, fine-tune all layers
- Shared training recipe, class-weighted cross-entropy (splits/class_weights.json)
- Best epoch chosen on validation balanced accuracy, test set evaluated once per run

"""
import argparse

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights

from config import (
    SEED, NUM_CLASSES, CLASS_NAMES,
    IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
)
from evaluate import evaluate


# ---------- Paths and training settings ----------

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = Path("/kaggle/input/datasets/aimanmasood3012/images-dataset/img224")
SPLIT_DIR = ROOT / "splits"
OUTPUT_DIR = ROOT / "outputs" / "baseline"

BATCH_SIZE = 32
MAX_EPOCHS = 20
PATIENCE = 5
BACKBONE_LR = 1e-4
FINAL_LAYER_LR = 1e-3
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 1
DROPOUT = 0.3                      # same as CB models
PRETRAINED_WEIGHTS = ResNet50_Weights.IMAGENET1K_V2   # same as CB models
NUM_WORKERS = 2


# ---------- Reproducibility ----------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------- Dataset ----------

class SkinLesionDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

        required = {"image", "label"}
        if not required.issubset(self.df.columns):
            raise ValueError(
                f"{csv_path} must contain columns {required}"
            )

        self.paths = []
        for image_id in self.df["image"].astype(str):
            filename = (
                image_id if image_id.endswith(".png")
                else image_id + ".png"
            )
            path = IMAGE_DIR / filename

            if not path.is_file():
                raise FileNotFoundError(
                    f"Image not found: {path}"
                )
            self.paths.append(path)

        self.labels = self.df["label"].astype(int).tolist()

        if not set(self.labels).issubset(set(range(NUM_CLASSES))):
            raise ValueError("CSV contains labels outside 0–7.")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, self.labels[index]


# Augmentation is applied to TRAINING images only.
# RandomRotation(180) = uniform angle in [-180, 180], i.e. the same full
# rotation range as Person C's JointAugment (0-360 degrees).
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=180),
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1,
        saturation=0.1,
        hue=0.02,
    ),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# No random augmentation on validation or test images.
eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


# ---------- Shared loss weights ----------

def load_class_weights():
    """Weighted cross-entropy weights from splits/class_weights.json (shared rule 4)."""
    with open(SPLIT_DIR / "class_weights.json") as f:
        data = json.load(f)
    if "class_names" in data and data["class_names"] != list(CLASS_NAMES):
        raise ValueError("class order in class_weights.json differs from config.CLASS_NAMES")
    return torch.tensor(data["weights"], dtype=torch.float32)


# ---------- Validation ----------

def run_validation(model, loader, device, criterion):
    model.eval()
    losses = []
    all_true, all_pred = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)          # fp32 (no autocast), same as CB
            loss = criterion(logits, labels)

            losses.append(loss.item())
            all_true.extend(labels.cpu().numpy())
            all_pred.extend(logits.argmax(dim=1).cpu().numpy())

    metrics = evaluate(all_true, all_pred)

    return (
        float(np.mean(losses)),
        metrics["balanced_accuracy"],
        metrics,
    )


# ---------- Training ----------

def main(seed=None, max_epochs=None):
    global SEED, MAX_EPOCHS, OUTPUT_DIR

    if seed is not None:
        SEED = int(seed)
    if max_epochs is not None:
        MAX_EPOCHS = int(max_epochs)
        if MAX_EPOCHS < 2:
            raise ValueError("max_epochs must be at least 2.")

    # Each seed gets its own output directory.
    OUTPUT_DIR = ROOT / "outputs" / f"baseline_seed{SEED}"

    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_ds = SkinLesionDataset(
        SPLIT_DIR / "train.csv", train_transform
    )
    val_ds = SkinLesionDataset(
        SPLIT_DIR / "val.csv", eval_transform
    )
    test_ds = SkinLesionDataset(
        SPLIT_DIR / "test.csv", eval_transform
    )

    print(
        f"Dataset sizes: train={len(train_ds)}, "
        f"val={len(val_ds)}, test={len(test_ds)}"
    )

    loader_args = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": device.type == "cuda",
    }

    # Seeded generator + drop_last: same data order logic as train_cb.py.
    gen = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_ds, shuffle=True,
        drop_last=len(train_ds) > BATCH_SIZE,
        generator=gen, **loader_args
    )
    val_loader = DataLoader(
        val_ds, shuffle=False, **loader_args
    )
    test_loader = DataLoader(
        test_ds, shuffle=False, **loader_args
    )

    # Shared class weights (splits/class_weights.json), label-index order.
    counts = np.bincount(
        train_ds.labels, minlength=NUM_CLASSES
    )
    if np.any(counts == 0):
        raise ValueError(
            f"At least one class is missing from train.csv: {counts}"
        )
    class_weights = load_class_weights().to(device)

    print("Class order:", CLASS_NAMES)
    print("Training class counts:", counts.tolist())
    print("Class weights:", [round(float(w), 4) for w in class_weights.cpu()])

    # ImageNet V2 pretrained ResNet-50 (same as CB); fine-tune all layers.
    # Head = Dropout(0.3) + Linear, same as the CB fusion head.
    model = resnet50(weights=PRETRAINED_WEIGHTS)
    model.fc = nn.Sequential(
        nn.Dropout(DROPOUT),
        nn.Linear(model.fc.in_features, NUM_CLASSES),
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    amp_enabled = device.type == 'cuda'
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    optimizer = torch.optim.AdamW([
        {
            "params": [
                p for name, p in model.named_parameters()
                if not name.startswith("fc.")
            ],
            "lr": BACKBONE_LR,
        },
        {
            "params": model.fc.parameters(),
            "lr": FINAL_LAYER_LR,
        },
    ], weight_decay=WEIGHT_DECAY)

    # One warm-up epoch, followed by cosine decay (stepped per epoch).
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=WARMUP_EPOCHS,
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=MAX_EPOCHS - WARMUP_EPOCHS,
        eta_min=1e-6,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[WARMUP_EPOCHS],
    )

    best_val_bal_acc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    checkpoint_path = OUTPUT_DIR / "best.pt"

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        batch_losses = []

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
            loss = criterion(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_losses.append(loss.item())

        train_loss = float(np.mean(batch_losses))

        val_loss, val_bal_acc, val_metrics = run_validation(
            model, val_loader, device, criterion
        )

        backbone_lr = optimizer.param_groups[0]["lr"]
        fc_lr = optimizer.param_groups[1]["lr"]

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_bal_acc={val_bal_acc:.4f} | "
            f"backbone_lr={backbone_lr:.2e} | "
            f"fc_lr={fc_lr:.2e}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_balanced_accuracy": val_bal_acc,
            "val_macro_f1": val_metrics["macro_f1"],
            "backbone_lr": backbone_lr,
            "fc_lr": fc_lr,
        })

        # Select the best checkpoint using validation balanced accuracy.
        if val_bal_acc > best_val_bal_acc + 1e-6:
            best_val_bal_acc = val_bal_acc
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_balanced_accuracy": best_val_bal_acc,
                "class_names": CLASS_NAMES,
                "seed": SEED,
            }, checkpoint_path)

            print("  Saved new best checkpoint.")
        else:
            epochs_without_improvement += 1

        # Step after the epoch; early stopping uses validation performance.
        scheduler.step()

        if epochs_without_improvement >= PATIENCE:
            print(
                f"Early stopping: no validation balanced-accuracy "
                f"improvement for {PATIENCE} epochs."
            )
            break

    # Training time and peak memory are measured BEFORE test evaluation,
    # the same way train_cb.py does it.
    train_seconds = time.time() - start_time
    peak_gpu_memory_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        if torch.cuda.is_available() else None
    )

    peak_gpu_memory_gb = (
        torch.cuda.max_memory_allocated() / 1e9
        if torch.cuda.is_available() else None
    )   # GB (1e9), same unit as train_cb.py

    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / "training_history.csv", index=False
    )

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation balanced accuracy: {best_val_bal_acc:.4f}")

    # Evaluate the TEST split once, after selecting the best checkpoint (fp32).
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_true, y_pred, y_prob = [], [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            probabilities = torch.softmax(model(images), dim=1)

            y_true.extend(labels.numpy())
            y_pred.extend(
                probabilities.argmax(dim=1).cpu().numpy()
            )
            y_prob.extend(probabilities.cpu().numpy())

    test_metrics = evaluate(
        y_true, y_pred, np.asarray(y_prob)
    )

    test_metrics["best_epoch"] = best_epoch
    test_metrics["best_val_balanced_accuracy"] = best_val_bal_acc
    test_metrics["class_names"] = CLASS_NAMES

    # Save per-image test predictions and class probabilities.
    prediction_df = pd.DataFrame({
        "image": test_ds.df["image"].astype(str).to_numpy(),
        "y_true": y_true,
        "y_pred": y_pred,
        "true_class": [CLASS_NAMES[int(i)] for i in y_true],
        "predicted_class": [CLASS_NAMES[int(i)] for i in y_pred],
    })
    probabilities = np.asarray(y_prob)
    for i, class_name in enumerate(CLASS_NAMES):
        prediction_df[f"prob_{class_name}"] = probabilities[:, i]
    prediction_df.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    # Same nested layout as Person C's metrics.json (metrics under "test").
    summary = {
        "run": f"baseline_seed{SEED}",
        "seed": SEED,
        "best_epoch": best_epoch,
        "best_val_balanced_accuracy": best_val_bal_acc,
        "test": test_metrics,
        "total_params_M": sum(p.numel() for p in model.parameters()) / 1e6,
        "train_seconds": train_seconds,
        "train_gpu_hours": (
            train_seconds / 3600 if torch.cuda.is_available() else None
        ),
        "peak_gpu_memory_GB": peak_gpu_memory_gb,
    }
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    pd.DataFrame(
        test_metrics["confusion_matrix"],
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    pd.DataFrame({
        "class": CLASS_NAMES,
        "recall": test_metrics["per_class_recall"],
    }).to_csv(
        OUTPUT_DIR / "per_class_recall.csv", index=False
    )

    print("\nFINAL TEST RESULTS")
    for key in [
        "accuracy", "balanced_accuracy", "macro_f1", "macro_auc"
    ]:
        print(f"{key}: {test_metrics[key]}")

    print("\nPer-class recall:")
    for name, recall in zip(
        CLASS_NAMES, test_metrics["per_class_recall"]
    ):
        print(f"{name}: {recall:.4f}")


    # Save training configuration and resource statistics.
    training_stats = {
        "seed": SEED,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_balanced_accuracy": float(best_val_bal_acc),
        "weight_decay": WEIGHT_DECAY,
        "dropout": DROPOUT,
        "pretrained_weights": str(PRETRAINED_WEIGHTS),
        "amp_enabled": amp_enabled,
        "train_seconds": round(train_seconds, 2),   # excludes test evaluation
        "train_gpu_hours": (
            round(train_seconds / 3600, 4) if torch.cuda.is_available() else None
        ),
        "runtime_seconds": round(time.time() - start_time, 2),  # includes test evaluation
        "peak_gpu_memory_mb": peak_gpu_memory_mb,   # measured before test evaluation
    }
    with open(OUTPUT_DIR / "training_stats.json", "w") as f:
        json.dump(training_stats, f, indent=2)

    print("\nOutputs saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    args = parser.parse_args()
    main(seed=args.seed, max_epochs=args.max_epochs)