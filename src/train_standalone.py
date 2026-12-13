"""Standalone EfficientNet-B0 and DeiT-Tiny training script (Person B).

Reuses cx_data.LesionDataset, train_cx helpers (set_seed, class_weights,
predict, save_preds), and evaluate.evaluate without modifying train_cx.py.

Run from the REPO ROOT:
    python src/train_standalone.py --arm effnet --train_csv splits/train_subset.csv --skip_test --seeds 42 43 44
    python src/train_standalone.py --arm deit --train_csv splits/train_subset.csv --skip_test --seeds 42 43 44
"""

import argparse
import json
import os
import time

import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import NUM_CLASSES, SPLIT_DIR
from cx_data import LesionDataset
from evaluate import evaluate
from train_cx import class_weights, predict, save_preds, set_seed

ARMS = {
    "effnet": "efficientnet_b0.ra_in1k",
    "deit": "deit_tiny_patch16_224.fb_in1k",
}


class StandaloneNet(nn.Module):
    """Wraps a timm classifier to return (logits, ()) for train_cx.predict."""

    def __init__(self, model_name, dropout=0.3, pretrained=True):
        super().__init__()
        self.net = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=NUM_CLASSES,
            drop_rate=dropout,
        )

    def forward(self, x):
        return self.net(x), ()


def param_groups(model, lr_backbone, lr_new, wd):
    head_mod = model.net.get_classifier()
    head_ids = {id(p) for p in head_mod.parameters()}
    groups = {"bb_d": [], "bb_n": [], "new_d": [], "new_n": []}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        prefix = "new" if id(p) in head_ids else "bb"
        suffix = "_n" if p.ndim < 2 else "_d"
        groups[prefix + suffix].append(p)
    spec = {
        "bb_d": (lr_backbone, wd),
        "bb_n": (lr_backbone, 0.0),
        "new_d": (lr_new, wd),
        "new_n": (lr_new, 0.0),
    }
    return [
        {"params": groups[k], "lr": spec[k][0], "weight_decay": spec[k][1]}
        for k in groups
        if groups[k]
    ]


def run(cfg, seed):
    set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg["amp"] and dev.type == "cuda"
    tag = "sub" if "subset" in os.path.basename(cfg["train_csv"]) else "full"
    name = f"{cfg['arm']}_{tag}_seed{seed}"
    out = os.path.join(cfg["out_dir"], name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**cfg, "seed": seed, "backbone": ARMS[cfg["arm"]]}, f, indent=2)

    model = StandaloneNet(
        ARMS[cfg["arm"]],
        dropout=cfg["dropout"],
        pretrained=cfg["pretrained"],
    ).to(dev)
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    lim, bs, nw = cfg["limit"], cfg["batch_size"], cfg["num_workers"]
    train_ds = LesionDataset(cfg["train_csv"], True, lim)
    val_ds = LesionDataset(os.path.join(SPLIT_DIR, "val.csv"), False, lim)
    gen = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(
        train_ds, bs, shuffle=True, num_workers=nw, generator=gen,
        pin_memory=dev.type == "cuda", drop_last=len(train_ds) > bs,
    )
    val_dl = DataLoader(val_ds, bs, shuffle=False, num_workers=nw)

    ce = nn.CrossEntropyLoss(weight=class_weights().to(dev))
    opt = torch.optim.AdamW(
        param_groups(model, cfg["lr_backbone"], cfg["lr_new"], cfg["weight_decay"])
    )
    wu = cfg["warmup_epochs"]
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt,
        [
            torch.optim.lr_scheduler.LinearLR(opt, 0.1, 1.0, total_iters=wu),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, cfg["epochs"] - wu), eta_min=1e-6
            ),
        ],
        milestones=[wu],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best, best_ep, bad, log, t0 = -1.0, 0, 0, [], time.time()
    ckpt = os.path.join(out, "best.pt")

    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        run_loss, seen = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=amp):
                logits, _ = model(x)
            loss = ce(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * len(y)
            seen += len(y)

        vp, vy, vl = predict(model, val_dl, ce, dev)
        vm = evaluate(vy, vp.argmax(1), vp)
        row = {
            "epoch": ep,
            "train_loss": run_loss / max(seen, 1),
            "val_loss": vl,
            "val_balanced_accuracy": vm["balanced_accuracy"],
            "val_macro_f1": vm["macro_f1"],
            "elapsed_s": time.time() - t0,
        }
        log.append(row)
        pd.DataFrame(log).to_csv(os.path.join(out, "train_log.csv"), index=False)
        print(
            f"[{name}] ep {ep}/{cfg['epochs']} train {row['train_loss']:.4f} "
            f"val_loss {vl:.4f} val_BA {vm['balanced_accuracy']:.4f}"
        )
        stop = False
        if vm["balanced_accuracy"] > best + 1e-6:
            best, best_ep, bad = vm["balanced_accuracy"], ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            stop = bad >= cfg["patience"]
        sched.step()
        if stop:
            print(f"[{name}] early stopping")
            break

    secs = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else None
    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
    vp, vy, _ = predict(model, val_dl, ce, dev)
    save_preds(val_ds.names, vy, vp, os.path.join(out, "val_predictions.csv"))
    summary = {
        "run": name,
        "seed": seed,
        "best_epoch": best_ep,
        "best_val_balanced_accuracy": best,
        "val": evaluate(vy, vp.argmax(1), vp),
        "params_total_M": n_total / 1e6,
        "params_trainable_M": n_train / 1e6,
        "train_seconds": secs,
        "peak_gpu_memory_GB": peak,
    }
    if not cfg["skip_test"]:
        test_ds = LesionDataset(os.path.join(SPLIT_DIR, "test.csv"), False, lim)
        tp, ty, _ = predict(model, DataLoader(test_ds, bs, shuffle=False, num_workers=nw), ce, dev)
        save_preds(test_ds.names, ty, tp, os.path.join(out, "test_predictions.csv"))
        summary["test"] = evaluate(ty, tp.argmax(1), tp)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{name}] DONE best_epoch={best_ep} val_BA={best:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--train_csv", default=os.path.join(SPLIT_DIR, "train.csv"))
    ap.add_argument("--skip_test", action="store_true")
    ap.add_argument("--out_dir", default="runs_cx")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr_backbone", type=float, default=1e-4)
    ap.add_argument("--lr_new", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--warmup_epochs", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--no_pretrained", action="store_true")
    a = ap.parse_args()
    cfg = vars(a)
    cfg["amp"] = not cfg.pop("no_amp")
    cfg["pretrained"] = not cfg.pop("no_pretrained")
    for s in cfg.pop("seeds"):
        run(cfg, s)
