
"""Person C: training script for CB-1, CB-All and the texture-only models.

Models (--model):
    cb1           ResNet-50 + LBP encoder              (E3)
    cb_all        ResNet-50 + LBP + wavelet encoders   (E4)
    lbp_only      LBP encoder + linear head            (E1, ensemble control)
    wavelet_only  wavelet encoder + linear head        (E2, ensemble control)

Run from the REPO ROOT.

Outputs per run:
    config.json, train_log.csv, best.pt,
    val_predictions.csv, test_predictions.csv, metrics.json
"""

import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import CLASS_NAMES, NUM_CLASSES, SPLIT_DIR
from evaluate import evaluate
from models_cb import (
    CBCNN,
    TextureClassifier,
    build_cb1,
    build_cb_all,
    count_params,
    param_groups,
)
from models_cb_attn import build_cb1_attn
from texture_maps import JointTextureDataset


# ---------------------------------------------------------------------------
# SETTINGS: keep aligned with train_baseline.py.
# ---------------------------------------------------------------------------

DEFAULTS = dict(
    model="cb1",
    seeds=[42],
    epochs=20,
    batch_size=32,
    lr_backbone=1e-4,
    lr_new=1e-3,
    weight_decay=1e-4,
    warmup_epochs=1,
    dropout=0.3,
    tex_drop=0.3,             
    fusion="concat",
    patience=5,
    amp=True,
    pretrained=True,
    num_workers=2,
    limit=None,
    train_frac=None,
    val_frac=None,
    nano=False,
    out_dir="runs",
    lbp_onehot=False,
    train_csv="train",
    texture="lbp",
)

RUN_TAG = {
    "resnet": "resnet50_rgb",
    "cb1": "cb1_lbp",
    "cb1_attn": "cb1_attn_lbp",
    "cb_all": "cball_lbp_wavelet",
    "lbp_only": "lbp_only",
    "wavelet_only": "wavelet_only",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_class_weights():
    with open(os.path.join(SPLIT_DIR, "class_weights.json")) as f:
        data = json.load(f)

    assert data["class_names"] == list(CLASS_NAMES), (
        "class order in class_weights.json differs from config"
    )

    # Original class weights; no square-root transformation.
    return torch.tensor(data["weights"], dtype=torch.float32)


def nano_csv(split, frac):
    """Create a fixed stratified subset for nano experiments."""
    out_dir = SPLIT_DIR + "_nano"
    os.makedirs(out_dir, exist_ok=True)

    path = os.path.join(
        out_dir,
        f"{split}_{int(round(frac * 100))}pct.csv"
    )

    if not os.path.exists(path):
        df = pd.read_csv(os.path.join(SPLIT_DIR, f"{split}.csv"))

        parts = [
            g.sample(
                min(len(g), max(5, int(round(len(g) * frac)))),
                random_state=42
            )
            for _, g in df.groupby("label")
        ]

        pd.concat(parts).sort_index().to_csv(path, index=False)

    return path


def build_model(cfg):
    m = cfg["model"]
    dp = cfg["dropout"]
    fu = cfg["fusion"]
    oh = cfg["lbp_onehot"]

    if m == "cb1":
        return (
            build_cb1(
                pretrained=cfg["pretrained"],
                dropout=dp,
                fusion=fu,
                lbp_onehot=oh
            ),
            ("rgb", "lbp")
        )

    if m == "resnet":
        return (
            CBCNN(
                use_lbp=False,
                use_wavelet=False,
                pretrained=cfg["pretrained"],
                dropout=dp
            ),
            ("rgb",)
        )

    if m == "cb1_attn":
        return (
            build_cb1_attn(
                pretrained=cfg["pretrained"],
                dropout=dp,
                lbp_onehot=oh
            ),
            ("rgb", "lbp")
        )

    if m == "cb_all":
        return (
            build_cb_all(
                pretrained=cfg["pretrained"],
                dropout=dp,
                fusion=fu,
                lbp_onehot=oh
            ),
            ("rgb", "lbp", "wavelet")
        )

    if m == "lbp_only":
        return (
            TextureClassifier(
                "lbp",
                dropout=dp,
                lbp_onehot=oh
            ),
            ("lbp",)
        )

    if m == "wavelet_only":
        return (
            TextureClassifier("wavelet", dropout=dp),
            ("wavelet",)
        )

    raise ValueError(f"Unknown model: {m}")


def make_optimizer(model, cfg):
    if hasattr(model, "backbone"):
        groups = param_groups(
            model,
            cfg["lr_backbone"],
            cfg["lr_new"],
            cfg["weight_decay"]
        )
    else:
        groups = [{
            "params": list(model.parameters()),
            "lr": cfg["lr_new"],
            "weight_decay": cfg["weight_decay"]
        }]

    return torch.optim.AdamW(groups)


def to_device(inputs, device):
    return {
        k: v.to(device, non_blocking=True)
        for k, v in inputs.items()
    }


@torch.no_grad()
def predict(model, loader, loss_fn, device):
    """Evaluation in fp32, without autocast."""
    model.eval()

    all_probs = []
    all_labels = []
    loss_sum = 0.0
    n = 0

    for inputs, y in loader:
        inputs = to_device(inputs, device)
        y = y.to(device)

        logits = model(**inputs)

        loss_sum += loss_fn(logits, y).item() * len(y)
        n += len(y)

        all_probs.append(
            torch.softmax(logits, dim=1).cpu().numpy()
        )
        all_labels.append(y.cpu().numpy())

    return (
        np.concatenate(all_probs),
        np.concatenate(all_labels),
        loss_sum / max(n, 1)
    )


def save_predictions(path, dataset, probs, labels):
    """Save predictions in the shared baseline-compatible format."""
    predictions = probs.argmax(axis=1)

    pred_df = pd.DataFrame({
        "image": dataset.names,
        "y_true": labels,
        "y_pred": predictions,
        "true_class": [
            CLASS_NAMES[int(i)] for i in labels
        ],
        "predicted_class": [
            CLASS_NAMES[int(i)] for i in predictions
        ],
    })

    for i, class_name in enumerate(CLASS_NAMES):
        pred_df[f"prob_{class_name}"] = probs[:, i]

    pred_df.to_csv(path, index=False)


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def run(cfg, seed):

    if cfg["epochs"] < 2:
        raise ValueError("epochs must be at least 2.")

    if not 0.0 <= cfg["tex_drop"] <= 1.0:
        raise ValueError("tex_drop must be between 0 and 1.")

    if cfg["texture"] != "lbp" and cfg["lbp_onehot"]:
        raise ValueError(
            f"Continuous filter --texture {cfg['texture']} cannot be used with --lbp_onehot."
        )

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_amp = bool(cfg["amp"]) and device.type == "cuda"

    is_cb = cfg["model"] in ("cb1", "cb_all")

    gated_tag = (
        "_gated"
        if is_cb and cfg["fusion"] == "gated"
        else ""
    )

    nano_tag = "_nano" if cfg["nano"] else ""

    oh_tag = (
        "_oh"
        if cfg["lbp_onehot"] and cfg["model"] != "wavelet_only"
        else ""
    )

    tex = cfg["texture"]
    base_tag = RUN_TAG[cfg["model"]]
    if tex != "lbp":
        if cfg["model"] == "cb1":
            base_tag = f"cb1_{tex}"
        elif cfg["model"] == "cb1_attn":
            base_tag = f"cb1_attn_{tex}"
        elif cfg["model"] == "cb_all":
            base_tag = f"cball_{tex}_wavelet"
        elif cfg["model"] == "lbp_only":
            base_tag = f"{tex}_only"

    run_name = (
        f"{base_tag}"
        f"{gated_tag}{oh_tag}{nano_tag}_seed{seed}"
    )

    out = os.path.join(cfg["out_dir"], run_name)
    os.makedirs(out, exist_ok=True)

    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(
            {
                **cfg,
                "seed": seed,
                "device": str(device),
                "amp_used": use_amp
            },
            f,
            indent=2
        )

    model, channels = build_model(cfg)
    model = model.to(device)

    total_params, _ = count_params(model)

    def ds(split, train):
        frac = {
            "train": cfg["train_frac"],
            "val": cfg["val_frac"]
        }.get(split)

        if frac:
            path = nano_csv(split, frac)
        elif split == "train":
            path = os.path.join(SPLIT_DIR, f"{cfg['train_csv']}.csv")
        else:
            path = os.path.join(SPLIT_DIR, f"{split}.csv")

        return JointTextureDataset(
            path,
            channels=channels,
            train=train,
            limit=None if frac else cfg["limit"],
            texture=cfg["texture"],
        )

    train_ds = ds("train", True)
    val_ds = ds("val", False)

    test_ds = (
        None if cfg["nano"] else ds("test", False)
    )

    bs = cfg["batch_size"]
    nw = cfg["num_workers"]

    gen = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=nw,
        pin_memory=device.type == "cuda",
        drop_last=len(train_ds) > bs,
        generator=gen
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=nw
    )

    test_loader = (
        None if test_ds is None else
        DataLoader(
            test_ds,
            batch_size=bs,
            shuffle=False,
            num_workers=nw
        )
    )

    # Original inverse-frequency class weights.
    loss_fn = nn.CrossEntropyLoss(
        weight=load_class_weights().to(device)
    )

    optimizer = make_optimizer(model, cfg)

    # Same scheduler as baseline.
    wu = cfg["warmup_epochs"]

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=wu
    )

    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["epochs"] - wu,
        eta_min=1e-6
    )

    sched = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[wu]
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_ba = -1.0
    best_epoch = 0
    bad_epochs = 0
    log = []

    ckpt_path = os.path.join(out, "best.pt")
    t_start = time.time()

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------

    for epoch in range(1, cfg["epochs"] + 1):

        model.train()

        run_loss = 0.0
        seen = 0

        for inputs, y in train_loader:

            inputs = to_device(inputs, device)
            y = y.to(device)

            # ---------------------------------------------------------------
            # Texture dropout:
            # Randomly zero all texture channels for selected samples.
            # RGB is never dropped.
            # ---------------------------------------------------------------

            if cfg["tex_drop"] > 0:

                for k in inputs:

                    if k != "rgb":

                        mask = (
                            torch.rand(
                                inputs[k].size(0),
                                device=inputs[k].device
                            ) < cfg["tex_drop"]
                        ).view(-1, 1, 1, 1)

                        inputs[k] = inputs[k].masked_fill(
                            mask,
                            0.0
                        )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                enabled=use_amp
            ):
                logits = model(**inputs)

            loss = loss_fn(logits.float(), y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            run_loss += loss.item() * len(y)
            seen += len(y)

        # Validation: no texture dropout is applied.
        val_probs, val_y, val_loss = predict(
            model,
            val_loader,
            loss_fn,
            device
        )

        val_m = evaluate(
            val_y,
            val_probs.argmax(1),
            val_probs
        )

        val_ba = val_m["balanced_accuracy"]
        val_f1 = val_m["macro_f1"]

        row = {
            "epoch": epoch,
            "train_loss": run_loss / max(seen, 1),
            "val_loss": val_loss,
            "val_balanced_accuracy": val_ba,
            "val_macro_f1": val_f1,
            "backbone_lr": optimizer.param_groups[0]["lr"],
            "fc_lr": optimizer.param_groups[-1]["lr"],
            "elapsed_s": time.time() - t_start,
            "attn_gamma": (model.attn.gamma.item() if hasattr(model, "attn") else None),
        }

        log.append(row)

        pd.DataFrame(log).to_csv(
            os.path.join(out, "train_log.csv"),
            index=False
        )

        print(
            f"[{run_name}] epoch {epoch}/{cfg['epochs']} "
            f"train_loss {row['train_loss']:.4f} "
            f"val_loss {val_loss:.4f} "
            f"val_BA {val_ba:.4f} "
            f"val_F1 {val_f1:.4f}"
        )

        stop = False

        if val_ba > best_ba + 1e-6:

            best_ba = val_ba
            best_epoch = epoch
            bad_epochs = 0

            torch.save(model.state_dict(), ckpt_path)

        else:

            bad_epochs += 1

            if bad_epochs >= cfg["patience"]:
                print(
                    f"[{run_name}] early stopping "
                    f"(no val improvement for {cfg['patience']} epochs)"
                )
                stop = True

        sched.step()

        if stop:
            break

    # -----------------------------------------------------------------------
    # Training time and GPU memory
    # -----------------------------------------------------------------------

    train_seconds = time.time() - t_start

    peak_gb = (
        torch.cuda.max_memory_allocated() / 1e9
        if device.type == "cuda"
        else None
    )

    # -----------------------------------------------------------------------
    # Nano mode: validation only
    # -----------------------------------------------------------------------

    if cfg["nano"]:

        summary = {
            "run": run_name,
            "seed": seed,
            "nano": True,
            "train_images": len(train_ds),
            "val_images": len(val_ds),
            "best_epoch": best_epoch,
            "best_val_balanced_accuracy": best_ba,
            "val_balanced_accuracy_by_epoch": [
                r["val_balanced_accuracy"] for r in log
            ],
            "train_seconds": train_seconds,
            "peak_gpu_memory_GB": peak_gb
        }

        with open(os.path.join(out, "metrics.json"), "w") as f:
            json.dump(summary, f, indent=2)

        print(
            f"[{run_name}] NANO DONE "
            f"best_epoch={best_epoch} val_BA={best_ba:.4f}"
        )

        return summary

    # -----------------------------------------------------------------------
    # Load best-validation checkpoint.
    # -----------------------------------------------------------------------

    model.load_state_dict(
        torch.load(ckpt_path, map_location=device)
    )

    # -----------------------------------------------------------------------
    # Save validation predictions for bias tuning.
    # -----------------------------------------------------------------------

    val_probs, val_y, _ = predict(
        model,
        val_loader,
        loss_fn,
        device
    )

    save_predictions(
        os.path.join(out, "val_predictions.csv"),
        val_ds,
        val_probs,
        val_y
    )

    # -----------------------------------------------------------------------
    # Test evaluation: performed once.
    # -----------------------------------------------------------------------

    test_probs, test_y, _ = predict(
        model,
        test_loader,
        loss_fn,
        device
    )

    test_pred = test_probs.argmax(1)

    test_metrics = evaluate(
        test_y,
        test_pred,
        test_probs
    )

    test_metrics["best_epoch"] = best_epoch
    test_metrics["best_val_balanced_accuracy"] = best_ba
    test_metrics["class_names"] = list(CLASS_NAMES)

    save_predictions(
        os.path.join(out, "test_predictions.csv"),
        test_ds,
        test_probs,
        test_y
    )

    # -----------------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------------

    summary = {
        "run": run_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_balanced_accuracy": best_ba,
        "test": test_metrics,
        "total_params_M": total_params / 1e6,
        "train_seconds": train_seconds,
        "train_gpu_hours": (
            train_seconds / 3600
            if device.type == "cuda"
            else None
        ),
        "peak_gpu_memory_GB": peak_gb
    }

    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    shown = {
        k: round(v, 4) if isinstance(v, float) else v
        for k, v in test_metrics.items()
        if k in (
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "macro_auc",
            "melanoma_recall"
        )
    }

    print(
        f"[{run_name}] DONE "
        f"best_epoch={best_epoch} "
        f"val_BA={best_ba:.4f} "
        f"TEST {shown}"
    )

    return summary


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

def parse_args():

    ap = argparse.ArgumentParser()

    d = DEFAULTS

    ap.add_argument("--lbp_onehot", action="store_true")

    ap.add_argument(
        "--model",
        default=d["model"],
        choices=list(RUN_TAG)
    )

    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=d["seeds"]
    )

    ap.add_argument("--epochs", type=int, default=d["epochs"])
    ap.add_argument("--batch_size", type=int, default=d["batch_size"])
    ap.add_argument("--lr_backbone", type=float, default=d["lr_backbone"])
    ap.add_argument("--lr_new", type=float, default=d["lr_new"])
    ap.add_argument("--weight_decay", type=float, default=d["weight_decay"])
    ap.add_argument("--warmup_epochs", type=int, default=d["warmup_epochs"])
    ap.add_argument("--dropout", type=float, default=d["dropout"])

    ap.add_argument(
        "--tex_drop",
        type=float,
        default=d["tex_drop"],
        help="probability of zeroing texture input per sample"
    )

    ap.add_argument(
        "--fusion",
        default=d["fusion"],
        choices=["concat", "gated"],
        help="how channels are fused (CB models only)"
    )

    ap.add_argument("--patience", type=int, default=d["patience"])
    ap.add_argument("--num_workers", type=int, default=d["num_workers"])
    ap.add_argument("--limit", type=int, default=d["limit"])
    ap.add_argument("--train_csv", default=d["train_csv"])
    ap.add_argument(
        "--texture",
        default=d["texture"],
        choices=["lbp", "sobel", "laplacian", "gabor"],
        help="texture filter map for texture branch",
    )

    ap.add_argument(
        "--train_frac",
        type=float,
        default=d["train_frac"]
    )

    ap.add_argument(
        "--val_frac",
        type=float,
        default=d["val_frac"]
    )

    ap.add_argument(
        "--nano",
        action="store_true",
        help="quick experiment: subsets, validation only, no test set"
    )

    ap.add_argument("--out_dir", default=d["out_dir"])

    ap.add_argument(
        "--no_amp",
        action="store_true",
        help="turn off mixed precision"
    )

    ap.add_argument(
        "--no_pretrained",
        action="store_true",
        help="random ResNet init (smoke tests only)"
    )

    a = ap.parse_args()

    cfg = vars(a)

    if cfg["nano"]:

        cfg["train_frac"] = cfg["train_frac"] or 0.1
        cfg["val_frac"] = cfg["val_frac"] or 0.3

        if cfg["out_dir"] == d["out_dir"]:
            cfg["out_dir"] = "runs_nano"

    cfg["amp"] = not cfg.pop("no_amp")
    cfg["pretrained"] = not cfg.pop("no_pretrained")

    return cfg


if __name__ == "__main__":

    cfg = parse_args()
    seeds = cfg.pop("seeds")

    for s in seeds:
        run(cfg, s)
