"""Person C: training script for CB-1, CB-All and the texture-only models.

Models (--model):
    cb1           ResNet-50 + LBP encoder              (E3)
    cb_all        ResNet-50 + LBP + wavelet encoders   (E4)
    lbp_only      LBP encoder + linear head            (E1, ensemble control)
    wavelet_only  wavelet encoder + linear head        (E2, ensemble control)

Run from the REPO ROOT (paths like "splits" and "cache" are relative):
    python src/train_cb.py --model cb1 --limit 200 --epochs 2      # smoke test
    python src/train_cb.py --model cb1 --seeds 42 43 44            # real runs

Aligned with Person B's train_baseline.py: same scheduler (per-epoch linear
warm-up from 0.1x, then cosine to 1e-6), same class weights, fp32 evaluation,
shared src/evaluate.py (evaluate(y_true, y_pred, y_prob)), and the same
prediction-file columns (image, y_true, y_pred, true_class, predicted_class,
prob_<class>).

Outputs per run in runs/<run_name>/ (do NOT push this folder to Git):
    config.json, train_log.csv, best.pt, test_predictions.csv, metrics.json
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
from evaluate import evaluate                       # shared evaluation (Person B)
from models_cb import TextureClassifier, build_cb1, build_cb_all, count_params, param_groups
from texture_maps import JointTextureDataset

# ---------------------------------------------------------------------------
# SETTINGS: must stay identical to train_baseline.py.
# ---------------------------------------------------------------------------
DEFAULTS = dict(
    model="cb1",             # cb1 | cb_all | lbp_only | wavelet_only
    seeds=[42],              # official seeds are 42 43 44
    epochs=20,
    batch_size=32,
    lr_backbone=1e-4,        # pretrained ResNet-50
    lr_new=1e-3,             # texture encoders + fusion layer (new layers)
    weight_decay=1e-4,
    warmup_epochs=1,         # linear warm-up (from 0.1x), then cosine to 1e-6
    dropout=0.3,
    fusion="concat",         # concat | gated  (CB models only)
    patience=5,             # early stopping on validation balanced accuracy
    amp=True,                # mixed precision for TRAINING only (GPU only)
    pretrained=True,         # ImageNet weights (IMAGENET1K_V2), same as baseline
    num_workers=2,
    limit=None,              # use only N random images per split (smoke test)
    train_frac=None,         # stratified fraction of train.csv (nano mode sets 0.1)
    val_frac=None,           # stratified fraction of val.csv (nano mode sets 0.3)
    nano=False,              # quick experiment: subsets, validation only, NO test set
    out_dir="runs",
)

RUN_TAG = {"cb1": "cb1_lbp", "cb_all": "cball_lbp_wavelet",
           "lbp_only": "lbp_only", "wavelet_only": "wavelet_only"}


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
    assert data["class_names"] == list(CLASS_NAMES), "class order in class_weights.json differs from config"
    return torch.tensor(data["weights"], dtype=torch.float32)


def nano_csv(split, frac):
    """Stratified subset of a split CSV (fixed seed 42, so the rows are the same for
    everyone). Saved in splits_nano/ so A and B can train on exactly the same rows."""
    out_dir = SPLIT_DIR + "_nano"
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{split}_{int(round(frac * 100))}pct.csv")
    if not os.path.exists(path):
        df = pd.read_csv(os.path.join(SPLIT_DIR, f"{split}.csv"))
        parts = [g.sample(min(len(g), max(5, int(round(len(g) * frac)))), random_state=42)
                 for _, g in df.groupby("label")]
        pd.concat(parts).sort_index().to_csv(path, index=False)
    return path


def build_model(cfg):
    m, dp, fu = cfg["model"], cfg["dropout"], cfg["fusion"]
    if m == "cb1":
        return build_cb1(pretrained=cfg["pretrained"], dropout=dp, fusion=fu), ("rgb", "lbp")
    if m == "cb_all":
        return build_cb_all(pretrained=cfg["pretrained"], dropout=dp, fusion=fu), ("rgb", "lbp", "wavelet")
    if m == "lbp_only":
        return TextureClassifier("lbp", dropout=dp), ("lbp",)
    if m == "wavelet_only":
        return TextureClassifier("wavelet", dropout=dp), ("wavelet",)
    raise ValueError(f"unknown model {m}")


def make_optimizer(model, cfg):
    if hasattr(model, "backbone"):   # CB models: small LR for ResNet, larger for new layers
        groups = param_groups(model, cfg["lr_backbone"], cfg["lr_new"], cfg["weight_decay"])
    else:                            # texture-only: everything is new
        groups = [{"params": list(model.parameters()), "lr": cfg["lr_new"],
                   "weight_decay": cfg["weight_decay"]}]
    return torch.optim.AdamW(groups)


def to_device(inputs, device):
    return {k: v.to(device, non_blocking=True) for k, v in inputs.items()}


@torch.no_grad()
def predict(model, loader, loss_fn, device):
    """Evaluation in fp32 (no autocast), same as the baseline."""
    model.eval()
    all_probs, all_labels, loss_sum, n = [], [], 0.0, 0
    for inputs, y in loader:
        inputs, y = to_device(inputs, device), y.to(device)
        logits = model(**inputs)
        loss_sum += loss_fn(logits, y).item() * len(y)
        n += len(y)
        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        all_labels.append(y.cpu().numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels), loss_sum / max(n, 1)


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
def run(cfg, seed):
    if cfg["epochs"] < 2:
        raise ValueError("epochs must be at least 2.")
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    is_cb = cfg["model"] in ("cb1", "cb_all")
    gated_tag = "_gated" if (is_cb and cfg["fusion"] == "gated") else ""
    nano_tag = "_nano" if cfg["nano"] else ""
    run_name = f"{RUN_TAG[cfg['model']]}{gated_tag}{nano_tag}_seed{seed}"   # e.g. cb1_lbp_gated_nano_seed42
    out = os.path.join(cfg["out_dir"], run_name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**cfg, "seed": seed, "device": str(device), "amp_used": use_amp}, f, indent=2)

    model, channels = build_model(cfg)
    model = model.to(device)
    total_params, _ = count_params(model)

    def ds(split, train):
        frac = {"train": cfg["train_frac"], "val": cfg["val_frac"]}.get(split)
        path = nano_csv(split, frac) if frac else os.path.join(SPLIT_DIR, f"{split}.csv")
        return JointTextureDataset(path, channels=channels, train=train,
                                   limit=None if frac else cfg["limit"])
    train_ds, val_ds = ds("train", True), ds("val", False)
    test_ds = None if cfg["nano"] else ds("test", False)   # nano mode never touches test
    bs, nw = cfg["batch_size"], cfg["num_workers"]
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw,
                              pin_memory=device.type == "cuda", drop_last=len(train_ds) > bs,
                              generator=gen)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)
    test_loader = (None if test_ds is None else
                   DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw))

    loss_fn = nn.CrossEntropyLoss(weight=load_class_weights().to(device))
    optimizer = make_optimizer(model, cfg)

    # Same scheduler as the baseline: per-epoch linear warm-up (0.1x -> 1x),
    # then cosine decay to 1e-6. Stepped once per epoch, after validation.
    wu = cfg["warmup_epochs"]
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=wu)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"] - wu, eta_min=1e-6)
    sched = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[wu])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best_ba, best_epoch, bad_epochs, log = -1.0, 0, 0, []
    ckpt_path = os.path.join(out, "best.pt")
    t_start = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        run_loss, seen = 0.0, 0
        for inputs, y in train_loader:
            inputs, y = to_device(inputs, device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(**inputs)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            run_loss += loss.item() * len(y)
            seen += len(y)

        val_probs, val_y, val_loss = predict(model, val_loader, loss_fn, device)
        val_m = evaluate(val_y, val_probs.argmax(1), val_probs)   # shared evaluate.py
        val_ba, val_f1 = val_m["balanced_accuracy"], val_m["macro_f1"]
        row = {"epoch": epoch, "train_loss": run_loss / max(seen, 1), "val_loss": val_loss,
               "val_balanced_accuracy": val_ba, "val_macro_f1": val_f1,
               "backbone_lr": optimizer.param_groups[0]["lr"],
               "fc_lr": optimizer.param_groups[-1]["lr"],
               "elapsed_s": time.time() - t_start}
        log.append(row)
        pd.DataFrame(log).to_csv(os.path.join(out, "train_log.csv"), index=False)
        print(f"[{run_name}] epoch {epoch}/{cfg['epochs']}  train_loss {row['train_loss']:.4f}  "
              f"val_loss {val_loss:.4f}  val_BA {val_ba:.4f}  val_F1 {val_f1:.4f}")

        stop = False
        if val_ba > best_ba + 1e-6:
            best_ba, best_epoch, bad_epochs = val_ba, epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                print(f"[{run_name}] early stopping (no val improvement for {cfg['patience']} epochs)")
                stop = True

        sched.step()          # step after the epoch, like the baseline
        if stop:
            break

    # Training time and peak memory measured BEFORE test evaluation (as in the baseline).
    train_seconds = time.time() - t_start
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None

    if cfg["nano"]:
        # Nano mode: validation only. Not for the report; the test set is never loaded.
        summary = {"run": run_name, "seed": seed, "nano": True,
                   "train_images": len(train_ds), "val_images": len(val_ds),
                   "best_epoch": best_epoch, "best_val_balanced_accuracy": best_ba,
                   "val_balanced_accuracy_by_epoch": [r["val_balanced_accuracy"] for r in log],
                   "train_seconds": train_seconds, "peak_gpu_memory_GB": peak_gb}
        with open(os.path.join(out, "metrics.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[{run_name}] NANO DONE best_epoch={best_epoch} val_BA={best_ba:.4f} "
              f"({len(train_ds)} train / {len(val_ds)} val images, test set not used)")
        return summary

    # ---- test set: evaluated ONCE, with the best-validation checkpoint (fp32) ----
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_probs, test_y, _ = predict(model, test_loader, loss_fn, device)
    test_pred = test_probs.argmax(1)
    test_metrics = evaluate(test_y, test_pred, test_probs)     # shared evaluate.py
    test_metrics["best_epoch"] = best_epoch
    test_metrics["best_val_balanced_accuracy"] = best_ba
    test_metrics["class_names"] = list(CLASS_NAMES)

    # Same prediction-file format as the baseline.
    pred_df = pd.DataFrame({
        "image": test_ds.names,
        "y_true": test_y,
        "y_pred": test_pred,
        "true_class": [CLASS_NAMES[int(i)] for i in test_y],
        "predicted_class": [CLASS_NAMES[int(i)] for i in test_pred],
    })
    for i, class_name in enumerate(CLASS_NAMES):
        pred_df[f"prob_{class_name}"] = test_probs[:, i]
    pred_df.to_csv(os.path.join(out, "test_predictions.csv"), index=False)

    summary = {"run": run_name, "seed": seed, "best_epoch": best_epoch, "best_val_balanced_accuracy": best_ba,
               "test": test_metrics, "total_params_M": total_params / 1e6,
               "train_seconds": train_seconds,
               "train_gpu_hours": train_seconds / 3600 if device.type == "cuda" else None,
               "peak_gpu_memory_GB": peak_gb}
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    shown = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in test_metrics.items()
             if k in ("accuracy", "balanced_accuracy", "macro_f1", "macro_auc", "melanoma_recall")}
    print(f"[{run_name}] DONE best_epoch={best_epoch} val_BA={best_ba:.4f}  TEST {shown}")
    return summary


def parse_args():
    ap = argparse.ArgumentParser()
    d = DEFAULTS
    ap.add_argument("--model", default=d["model"], choices=list(RUN_TAG))
    ap.add_argument("--seeds", type=int, nargs="+", default=d["seeds"])
    ap.add_argument("--epochs", type=int, default=d["epochs"])
    ap.add_argument("--batch_size", type=int, default=d["batch_size"])
    ap.add_argument("--lr_backbone", type=float, default=d["lr_backbone"])
    ap.add_argument("--lr_new", type=float, default=d["lr_new"])
    ap.add_argument("--weight_decay", type=float, default=d["weight_decay"])
    ap.add_argument("--warmup_epochs", type=int, default=d["warmup_epochs"])
    ap.add_argument("--dropout", type=float, default=d["dropout"])
    ap.add_argument("--fusion", default=d["fusion"], choices=["concat", "gated"],
                    help="how channels are fused (CB models only)")
    ap.add_argument("--patience", type=int, default=d["patience"])
    ap.add_argument("--num_workers", type=int, default=d["num_workers"])
    ap.add_argument("--limit", type=int, default=d["limit"], help="use N random images per split")
    ap.add_argument("--train_frac", type=float, default=d["train_frac"],
                    help="stratified fraction of train.csv to use")
    ap.add_argument("--val_frac", type=float, default=d["val_frac"],
                    help="stratified fraction of val.csv to use")
    ap.add_argument("--nano", action="store_true",
                    help="quick experiment: 10%% train, 30%% val, no test set, output in runs_nano/")
    ap.add_argument("--out_dir", default=d["out_dir"])
    ap.add_argument("--no_amp", action="store_true", help="turn off mixed precision")
    ap.add_argument("--no_pretrained", action="store_true", help="random ResNet init (smoke tests only)")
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