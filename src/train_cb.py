"""Person C: training script for CB-1, CB-All and the texture-only models.

Models (--model):
    cb1           ResNet-50 + LBP encoder              (E3)
    cb_all        ResNet-50 + LBP + wavelet encoders   (E4)
    lbp_only      LBP encoder + linear head            (E1, ensemble control)
    wavelet_only  wavelet encoder + linear head        (E2, ensemble control)

Run from the REPO ROOT (paths like "splits" and "cache" are relative):
    python src/train_cb.py --model cb1 --limit 200 --epochs 2      # smoke test
    python src/train_cb.py --model cb1 --seeds 42 43 44            # real runs

Everything you may want to change lives in DEFAULTS below, or on the command line
(e.g. --epochs 15 --batch_size 64 --lr_new 5e-4).

Rules followed: weighted cross-entropy from splits/class_weights.json, best epoch
chosen on VALIDATION balanced accuracy, test set evaluated ONCE per run after
training, seeds change init and data order only (splits are fixed).

Outputs per run in runs/<run_name>/ (do NOT push this folder to Git):
    config.json, train_log.csv, best.pt, test_predictions.csv, metrics.json
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from config import CLASS_NAMES, NUM_CLASSES, SPLIT_DIR
from models_cb import TextureClassifier, build_cb1, build_cb_all, count_params, param_groups
from texture_maps import JointTextureDataset

# ---------------------------------------------------------------------------
# SETTINGS: TEMPORARY until Person B freezes the shared recipe. Change them here
# (or with command-line flags) so CB uses the SAME recipe as the baseline.
# ---------------------------------------------------------------------------
DEFAULTS = dict(
    model="cb1",             # cb1 | cb_all | lbp_only | wavelet_only
    seeds=[42],              # official seeds are 42 43 44
    epochs=20,
    batch_size=32,
    lr_backbone=1e-4,        # pretrained ResNet-50
    lr_new=1e-3,             # texture encoders + fusion layer (new layers)
    weight_decay=1e-4,
    warmup_epochs=1,         # linear warm-up, then cosine decay
    dropout=0.3,
    patience=5,              # early stopping on validation balanced accuracy
    amp=True,                # mixed precision (GPU only)
    pretrained=True,         # ImageNet weights (IMAGENET1K_V2)
    num_workers=2,
    limit=None,              # use only N random images per split (smoke test)
    out_dir="runs",
    use_shared_eval=False,   # set True when B's src/evaluate.py is ready
)

RUN_TAG = {"cb1": "cb1_lbp", "cb_all": "cball_lbp_wavelet",
           "lbp_only": "lbp_only", "wavelet_only": "wavelet_only"}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _macro_auc(y_true, probs):
    """One-vs-rest AUC averaged over classes that have both positives and negatives."""
    from sklearn.metrics import roc_auc_score
    aucs = []
    for c in range(NUM_CLASSES):
        pos = int((y_true == c).sum())
        if 0 < pos < len(y_true):
            aucs.append(roc_auc_score((y_true == c).astype(int), probs[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def compute_metrics(y_true, probs):
    """TEMPORARY metrics (same definitions as the project table)."""
    y_pred = probs.argmax(1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    support = cm.sum(1)
    per_class = np.divide(np.diag(cm), support, out=np.zeros(NUM_CLASSES), where=support > 0)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(range(NUM_CLASSES)), zero_division=0)),
        "macro_auc": _macro_auc(y_true, probs),
        "melanoma_recall": float(per_class[0]) if support[0] else float("nan"),
        "per_class_recall": per_class.tolist(),   # order: MEL NV BCC AK BKL DF VASC SCC
        "confusion_matrix": cm.tolist(),
    }


def final_metrics(y_true, probs, use_shared):
    """Test-set metrics. When B's evaluate.py is ready, set use_shared_eval=True and
    adapt the two marked lines to B's function name and signature."""
    if use_shared:
        from evaluate import evaluate as shared_eval      # <-- B's function name
        return shared_eval(y_true, probs)                 # <-- B's arguments
    return compute_metrics(y_true, probs)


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


def build_model(cfg):
    m, dp = cfg["model"], cfg["dropout"]
    if m == "cb1":
        return build_cb1(pretrained=cfg["pretrained"], dropout=dp), ("rgb", "lbp")
    if m == "cb_all":
        return build_cb_all(pretrained=cfg["pretrained"], dropout=dp), ("rgb", "lbp", "wavelet")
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
def predict(model, loader, loss_fn, device, use_amp):
    model.eval()
    all_probs, all_labels, loss_sum, n = [], [], 0.0, 0
    for inputs, y in loader:
        inputs, y = to_device(inputs, device), y.to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(**inputs)
        loss_sum += loss_fn(logits.float(), y).item() * len(y)
        n += len(y)
        all_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        all_labels.append(y.cpu().numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels), loss_sum / max(n, 1)


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
def run(cfg, seed):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    run_name = f"{RUN_TAG[cfg['model']]}_seed{seed}"
    out = os.path.join(cfg["out_dir"], run_name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**cfg, "seed": seed, "device": str(device), "amp_used": use_amp}, f, indent=2)

    model, channels = build_model(cfg)
    model = model.to(device)
    total_params, _ = count_params(model)

    def ds(split, train):
        return JointTextureDataset(os.path.join(SPLIT_DIR, f"{split}.csv"),
                                   channels=channels, train=train, limit=cfg["limit"])
    train_ds, val_ds, test_ds = ds("train", True), ds("val", False), ds("test", False)
    bs, nw = cfg["batch_size"], cfg["num_workers"]
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw,
                              pin_memory=device.type == "cuda", drop_last=len(train_ds) > bs,
                              generator=gen)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw)

    loss_fn = nn.CrossEntropyLoss(weight=load_class_weights().to(device))
    optimizer = make_optimizer(model, cfg)
    steps_per_epoch = len(train_loader)
    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = max(1, cfg["warmup_epochs"] * steps_per_epoch)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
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
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(**inputs)
            loss = loss_fn(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            sched.step()
            run_loss += loss.item() * len(y)
            seen += len(y)

        val_probs, val_y, val_loss = predict(model, val_loader, loss_fn, device, use_amp)
        val_ba = float(balanced_accuracy_score(val_y, val_probs.argmax(1)))
        val_f1 = float(f1_score(val_y, val_probs.argmax(1), average="macro", zero_division=0))
        row = {"epoch": epoch, "train_loss": run_loss / max(seen, 1), "val_loss": val_loss,
               "val_balanced_acc": val_ba, "val_macro_f1": val_f1,
               "lr": optimizer.param_groups[0]["lr"], "elapsed_s": time.time() - t_start}
        log.append(row)
        pd.DataFrame(log).to_csv(os.path.join(out, "train_log.csv"), index=False)
        print(f"[{run_name}] epoch {epoch}/{cfg['epochs']}  train_loss {row['train_loss']:.4f}  "
              f"val_loss {val_loss:.4f}  val_BA {val_ba:.4f}  val_F1 {val_f1:.4f}")

        if val_ba > best_ba + 1e-6:
            best_ba, best_epoch, bad_epochs = val_ba, epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                print(f"[{run_name}] early stopping (no val improvement for {cfg['patience']} epochs)")
                break

    train_seconds = time.time() - t_start
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None

    # ---- test set: evaluated ONCE, with the best-validation checkpoint ----
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_probs, test_y, _ = predict(model, test_loader, loss_fn, device, use_amp)
    test_metrics = final_metrics(test_y, test_probs, cfg["use_shared_eval"])

    pred_df = pd.DataFrame(test_probs, columns=[f"p_{c}" for c in CLASS_NAMES])
    pred_df.insert(0, "label", test_y)
    pred_df.insert(0, "image", test_ds.names)
    pred_df.to_csv(os.path.join(out, "test_predictions.csv"), index=False)

    summary = {"run": run_name, "seed": seed, "best_epoch": best_epoch, "best_val_balanced_acc": best_ba,
               "test": test_metrics, "total_params_M": total_params / 1e6,
               "train_seconds": train_seconds, "train_gpu_hours": train_seconds / 3600 if device.type == "cuda" else None,
               "peak_gpu_memory_GB": peak_gb}
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    shown = {k: round(v, 4) for k, v in test_metrics.items() if isinstance(v, float)}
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
    ap.add_argument("--patience", type=int, default=d["patience"])
    ap.add_argument("--num_workers", type=int, default=d["num_workers"])
    ap.add_argument("--limit", type=int, default=d["limit"], help="use N random images per split")
    ap.add_argument("--out_dir", default=d["out_dir"])
    ap.add_argument("--no_amp", action="store_true", help="turn off mixed precision")
    ap.add_argument("--no_pretrained", action="store_true", help="random ResNet init (smoke tests only)")
    ap.add_argument("--use_shared_eval", action="store_true", help="use B's src/evaluate.py for test metrics")
    a = ap.parse_args()
    cfg = vars(a)
    cfg["amp"] = not cfg.pop("no_amp")
    cfg["pretrained"] = not cfg.pop("no_pretrained")
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    seeds = cfg.pop("seeds")
    for s in seeds:
        run(cfg, s)