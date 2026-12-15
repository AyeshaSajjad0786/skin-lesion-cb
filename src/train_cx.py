"""Shared training script, all arms.  Run from the REPO ROOT:
python src/train_cx.py --arm a0 --train_csv splits/train_subset.csv --skip_test --seeds 42 43 44
"""
import argparse, json, os, random, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from config import CLASS_NAMES, SPLIT_DIR
from evaluate import evaluate
from cx_data import LesionDataset
from cx_models import build_model, param_groups, ARMS


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def class_weights():
    d = json.load(open(os.path.join(SPLIT_DIR, "class_weights.json")))
    assert d["class_names"] == list(CLASS_NAMES)
    return torch.tensor(d["weights"], dtype=torch.float32)


@torch.no_grad()
def predict(model, loader, ce, dev):
    model.eval()
    P, Y, tot, n, wsum = [], [], 0.0, 0, None
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        logits, _ = model(x)
        tot += ce(logits, y).item() * len(y); n += len(y)
        if getattr(model, "bcaf", None) is not None and model.bcaf.last_w is not None:
            w = model.bcaf.last_w.float().sum(0)
            wsum = w if wsum is None else wsum + w
        P.append(torch.softmax(logits, 1).cpu().numpy()); Y.append(y.cpu().numpy())
    model.val_gate = None if wsum is None else (wsum / max(n, 1)).tolist()
    return np.concatenate(P), np.concatenate(Y), tot / max(n, 1)


def save_preds(names, y, p, path):
    df = pd.DataFrame({"image": names, "y_true": y, "y_pred": p.argmax(1),
                       "true_class": [CLASS_NAMES[i] for i in y],
                       "predicted_class": [CLASS_NAMES[i] for i in p.argmax(1)]})
    for i, c in enumerate(CLASS_NAMES):
        df[f"prob_{c}"] = p[:, i]
    df.to_csv(path, index=False)


def run(cfg, seed):
    set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg["amp"] and dev.type == "cuda"
    tag = "sub" if "subset" in os.path.basename(cfg["train_csv"]) else "full"
    name = f"{cfg['arm']}_{tag}{cfg['tag']}_seed{seed}"
    out = os.path.join(cfg["out_dir"], name); os.makedirs(out, exist_ok=True)
    json.dump({**cfg, "seed": seed}, open(os.path.join(out, "config.json"), "w"), indent=2)

    model = build_model(cfg["arm"], dropout=cfg["dropout"], gamma_init=cfg["gamma_init"],
                        stream_drop=cfg["stream_drop"], gate_norm=cfg["gate_norm"]).to(dev)
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    lim, bs, nw = cfg["limit"], cfg["batch_size"], cfg["num_workers"]
    train_ds = LesionDataset(cfg["train_csv"], True, lim)
    val_ds = LesionDataset(os.path.join(SPLIT_DIR, "val.csv"), False, lim)
    gen = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(train_ds, bs, shuffle=True, num_workers=nw, generator=gen,
                          pin_memory=dev.type == "cuda", drop_last=len(train_ds) > bs)
    val_dl = DataLoader(val_ds, bs, shuffle=False, num_workers=nw)

    ce = nn.CrossEntropyLoss(weight=class_weights().to(dev))
    opt = torch.optim.AdamW(param_groups(model, cfg["lr_backbone"], cfg["lr_new"],
                                         cfg["lr_gate"], cfg["weight_decay"], cfg["lr_gate_w"]))
    wu = cfg["warmup_epochs"]
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, 0.1, 1.0, total_iters=wu),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"] - wu, eta_min=1e-6)],
        milestones=[wu])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best, best_ep, bad, log, t0 = -1.0, 0, 0, [], time.time()
    ckpt = os.path.join(out, "best.pt")
    for ep in range(1, cfg["epochs"] + 1):
        model.train(); run_loss, seen = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=amp):
                logits, aux = model(x)
            loss = main = ce(logits.float(), y)
            for a in aux:                                   # deep supervision on each auxiliary stream
                loss = loss + cfg["aux_loss_w"] * ce(a.float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run_loss += main.item() * len(y); seen += len(y)
        vp, vy, vl = predict(model, val_dl, ce, dev)
        vm = evaluate(vy, vp.argmax(1), vp)
        row = {"epoch": ep, "train_loss": run_loss / max(seen, 1), "val_loss": vl,
               "val_balanced_accuracy": vm["balanced_accuracy"], "val_macro_f1": vm["macro_f1"],
               "elapsed_s": time.time() - t0, **model.stats()}
        log.append(row); pd.DataFrame(log).to_csv(os.path.join(out, "train_log.csv"), index=False)
        print(f"[{name}] ep {ep}/{cfg['epochs']} train {row['train_loss']:.4f} val_loss {vl:.4f} "
              f"val_BA {vm['balanced_accuracy']:.4f} {model.stats()}")
        stop = False
        if vm["balanced_accuracy"] > best + 1e-6:
            best, best_ep, bad = vm["balanced_accuracy"], ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            stop = bad >= cfg["patience"]
        sched.step()
        if stop:
            print(f"[{name}] early stopping"); break

    secs = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else None
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    vp, vy, _ = predict(model, val_dl, ce, dev)
    save_preds(val_ds.names, vy, vp, os.path.join(out, "val_predictions.csv"))
    summary = {"run": name, "seed": seed, "best_epoch": best_ep, "best_val_balanced_accuracy": best,
               "val": evaluate(vy, vp.argmax(1), vp), "params_total_M": n_total / 1e6,
               "params_trainable_M": n_train / 1e6, "train_seconds": secs, "peak_gpu_memory_GB": peak,
               "final_stats": model.stats()}
    if not cfg["skip_test"]:                                # full-data stage only, once per run
        test_ds = LesionDataset(os.path.join(SPLIT_DIR, "test.csv"), False, lim)
        tp, ty, _ = predict(model, DataLoader(test_ds, bs, shuffle=False, num_workers=nw), ce, dev)
        save_preds(test_ds.names, ty, tp, os.path.join(out, "test_predictions.csv"))
        summary["test"] = evaluate(ty, tp.argmax(1), tp)
    json.dump(summary, open(os.path.join(out, "metrics.json"), "w"), indent=2)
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
    ap.add_argument("--lr_gate", type=float, default=3e-3)
    ap.add_argument("--lr_gate_w", type=float, default=None, help="separate LR for the gate weights (default: --lr_gate)")
    ap.add_argument("--gate_norm", action="store_true", help="LayerNorm on the gate input (multi-stream arms only)")
    ap.add_argument("--tag", default="", help="suffix for the run folder name, e.g. _gnorm")
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--warmup_epochs", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--gamma_init", type=float, default=0.1)
    ap.add_argument("--stream_drop", type=float, default=0.2)
    ap.add_argument("--aux_loss_w", type=float, default=0.1)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no_amp", action="store_true")
    a = ap.parse_args()
    cfg = vars(a); cfg["amp"] = not cfg.pop("no_amp")
    for s in cfg.pop("seeds"):
        run(cfg, s)