"""Compute per-seed metrics, summary tables, confusion matrices, and paired comparisons.

Reads:  <runs_dir>/{arm}_{tag}_seed{seed}/{split}_predictions.csv
        (joined on image with splits/{split}.csv to obtain group_id)
Writes: <out_dir>/per_seed.csv, summary.csv, per_class_recall.csv,
        paired_diffs.csv, cm_<arm>.png
"""

import argparse
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from config import CLASS_NAMES, NUM_CLASSES, SPLIT_DIR  # noqa: E402
from evaluate import evaluate  # noqa: E402

MEL_IDX = CLASS_NAMES.index("MEL")
PROB_COLS = [f"prob_{c}" for c in CLASS_NAMES]
REQ_COLS = {"image", "y_true", "y_pred", "true_class", "predicted_class", *PROB_COLS}
PAIRED_COMPARISONS = [
    ("bctrl", "b"),
    ("bctrl", "a"),
    ("e", "b"),
    ("e", "bctrl"),
    ("b", "n"),
    ("e", "a0"),
    ("bctrl", "a0"),
]


def load_group_map(split_csv):
    if not os.path.isfile(split_csv):
        raise FileNotFoundError(f"Split CSV not found for group_id lookup: {split_csv}")
    sdf = pd.read_csv(split_csv)
    if "image" not in sdf.columns or "group_id" not in sdf.columns:
        raise ValueError(f"{split_csv} must contain 'image' and 'group_id' columns")
    if sdf["image"].duplicated().any():
        raise ValueError(f"{split_csv} contains duplicate image IDs")
    return sdf.set_index("image")["group_id"]


def discover_predictions(runs_dir, tag, split, seeds, group_map):
    rx = re.compile(rf"^(.+)_{re.escape(tag)}_seed(\d+)$")
    found = {}
    seed_set = set(seeds)
    if not os.path.isdir(runs_dir):
        return found
    for entry in sorted(os.listdir(runs_dir)):
        run_path = os.path.join(runs_dir, entry)
        if not os.path.isdir(run_path):
            continue
        m = rx.match(entry)
        if not m:
            continue
        arm, seed = m.group(1), int(m.group(2))
        if seed not in seed_set:
            continue
        pred_path = os.path.join(run_path, f"{split}_predictions.csv")
        if not os.path.isfile(pred_path):
            continue
        df = pd.read_csv(pred_path)
        missing = REQ_COLS - set(df.columns)
        if missing:
            raise ValueError(f"{pred_path} is missing required columns: {sorted(missing)}")
        df["group_id"] = df["image"].map(group_map)
        if df["group_id"].isna().any():
            missing_imgs = df.loc[df["group_id"].isna(), "image"].tolist()[:5]
            raise ValueError(
                f"{pred_path} has images missing from split CSV group_id map: {missing_imgs}"
            )
        found.setdefault(arm, {})[seed] = df
    return found


def mcnemar_pvalue(y_true, pred_a, pred_b):
    corr_a = (pred_a == y_true)
    corr_b = (pred_b == y_true)
    n10 = int(np.sum(corr_a & (~corr_b)))
    n01 = int(np.sum((~corr_a) & corr_b))
    n_disc = n10 + n01
    if n_disc == 0:
        return 1.0
    return float(stats.binomtest(min(n10, n01), n=n_disc, p=0.5).pvalue)


def group_bootstrap_ci(seed_data, n_boot=2000, boot_seed=42):
    """Resample whole group_id groups (same groups for both arms across seeds)."""
    ref_groups = seed_data[0]["groups"]
    unique_groups = np.unique(ref_groups)
    n_groups = len(unique_groups)

    # Pre-index row positions for each group_id (identical image order across seeds).
    group_to_idx = {g: np.where(ref_groups == g)[0] for g in unique_groups}
    for item in seed_data[1:]:
        if not np.array_equal(item["groups"], ref_groups):
            raise ValueError("group_id order differs across seeds.")

    rng = np.random.default_rng(boot_seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
        idx = np.concatenate([group_to_idx[g] for g in sampled_groups])
        seed_diffs = []
        for item in seed_data:
            y = item["y"][idx]
            ba_a = balanced_accuracy_score(y, item["pa"][idx])
            ba_b = balanced_accuracy_score(y, item["pb"][idx])
            seed_diffs.append(ba_a - ba_b)
        boot_diffs[b] = float(np.mean(seed_diffs))

    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    return float(lo), float(hi)


def plot_confusion_matrix(cm, arm, split, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(NUM_CLASSES),
        yticks=np.arange(NUM_CLASSES),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted class",
        ylabel="True class",
        title=f"Confusion Matrix: {arm} ({split}, summed across seeds)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{int(cm[i, j])}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate final metrics tables and paired stats.")
    parser.add_argument("--runs_dir", default="runs_cx")
    parser.add_argument("--tag", choices=["sub", "full"], default="sub")
    parser.add_argument("--split", default="val")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--split_csv", default=None, help="Optional override for splits/<split>.csv")
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--boot_seed", type=int, default=42)
    args = parser.parse_args()

    split_csv = args.split_csv or os.path.join(SPLIT_DIR, f"{args.split}.csv")
    group_map = load_group_map(split_csv)

    os.makedirs(args.out_dir, exist_ok=True)
    found = discover_predictions(args.runs_dir, args.tag, args.split, args.seeds, group_map)
    if not found:
        raise FileNotFoundError(
            f"No matching *_{args.tag}_seed*/{args.split}_predictions.csv files found in "
            f"{args.runs_dir} for seeds {args.seeds}"
        )

    per_seed_rows = []
    recall_rows = []
    cm_by_arm = {}

    for arm in sorted(found):
        arm_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        for seed in sorted(found[arm]):
            df = found[arm][seed]
            y_true = df["y_true"].to_numpy(dtype=int)
            y_prob = df[PROB_COLS].to_numpy(dtype=np.float64)
            y_pred = y_prob.argmax(axis=1)

            m = evaluate(y_true, y_pred, y_prob)
            mel_rec = float(m["per_class_recall"][MEL_IDX])
            per_seed_rows.append({
                "arm": arm,
                "seed": seed,
                "balanced_accuracy": m["balanced_accuracy"],
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "macro_auc": m["macro_auc"],
                "melanoma_recall": mel_rec,
            })

            rec_row = {"arm": arm, "seed": seed}
            for idx, cname in enumerate(CLASS_NAMES):
                rec_row[cname] = m["per_class_recall"][idx]
            recall_rows.append(rec_row)

            arm_cm += np.asarray(m["confusion_matrix"], dtype=np.int64)

        cm_by_arm[arm] = arm_cm
        cm_path = os.path.join(args.out_dir, f"cm_{arm}.png")
        plot_confusion_matrix(arm_cm, arm, args.split, cm_path)

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(os.path.join(args.out_dir, "per_seed.csv"), index=False)

    recall_df = pd.DataFrame(recall_rows)
    recall_df.to_csv(os.path.join(args.out_dir, "per_class_recall.csv"), index=False)

    metric_cols = ["balanced_accuracy", "accuracy", "macro_f1", "macro_auc", "melanoma_recall"]
    summary_rows = []
    for arm, grp in per_seed_df.groupby("arm", sort=True):
        row = {"arm": arm, "n_seeds": len(grp)}
        for col in metric_cols:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else np.nan
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(args.out_dir, "summary.csv"), index=False)

    print("=== Summary (mean +/- sample std) ===")
    print(summary_df.to_string(index=False))

    # Paired comparisons
    paired_rows = []
    print("\n=== Paired Balanced Accuracy Comparisons ===")
    for arm_a, arm_b in PAIRED_COMPARISONS:
        missing_arms = [a for a in (arm_a, arm_b) if a not in found]
        if missing_arms:
            print(f"[SKIP] {arm_a} vs {arm_b}: missing arm(s): {', '.join(missing_arms)}")
            continue

        common_seeds = sorted(set(found[arm_a]) & set(found[arm_b]))
        if not common_seeds:
            print(f"[SKIP] {arm_a} vs {arm_b}: no overlapping seeds")
            continue

        seed_data = []
        seed_diffs = []
        mcnemar_pvals = {}
        for seed in common_seeds:
            df_a = found[arm_a][seed].set_index("image").sort_index()
            df_b = found[arm_b][seed].set_index("image").sort_index()
            if not df_a.index.equals(df_b.index):
                raise ValueError(f"Image mismatch for {arm_a} vs {arm_b} on seed {seed}")
            y = df_a["y_true"].to_numpy(dtype=int)
            if not np.array_equal(y, df_b["y_true"].to_numpy(dtype=int)):
                raise ValueError(f"Label mismatch for {arm_a} vs {arm_b} on seed {seed}")
            groups = df_a["group_id"].to_numpy()
            if not np.array_equal(groups, df_b["group_id"].to_numpy()):
                raise ValueError(f"group_id mismatch for {arm_a} vs {arm_b} on seed {seed}")

            pa = df_a[PROB_COLS].to_numpy(dtype=np.float64).argmax(axis=1)
            pb = df_b[PROB_COLS].to_numpy(dtype=np.float64).argmax(axis=1)

            ba_diff = balanced_accuracy_score(y, pa) - balanced_accuracy_score(y, pb)
            p_mc = mcnemar_pvalue(y, pa, pb)
            seed_diffs.append(ba_diff)
            mcnemar_pvals[seed] = p_mc
            seed_data.append({"seed": seed, "y": y, "groups": groups, "pa": pa, "pb": pb})

        ci_lo, ci_hi = group_bootstrap_ci(seed_data, n_boot=args.n_boot, boot_seed=args.boot_seed)
        mean_diff = float(np.mean(seed_diffs))
        row = {
            "comparison": f"{arm_a} vs {arm_b}",
            "mean_ba_diff": mean_diff,
            "boot_95ci_lo": ci_lo,
            "boot_95ci_hi": ci_hi,
        }
        for seed, d in zip(common_seeds, seed_diffs):
            row[f"diff_seed{seed}"] = d
            row[f"mcnemar_p_seed{seed}"] = mcnemar_pvals[seed]
        paired_rows.append(row)

        per_seed_str = ", ".join(
            f"s{s}: diff={d:+.4f} (McNemar p={mcnemar_pvals[s]:.4g})"
            for s, d in zip(common_seeds, seed_diffs)
        )
        print(
            f"{arm_a} vs {arm_b}: mean_diff={mean_diff:+.4f}, "
            f"95% group-boot CI=[{ci_lo:+.4f}, {ci_hi:+.4f}] | {per_seed_str}"
        )

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(os.path.join(args.out_dir, "paired_diffs.csv"), index=False)
    print(f"\nSaved tables and confusion matrices to: {args.out_dir}")


if __name__ == "__main__":
    main()
