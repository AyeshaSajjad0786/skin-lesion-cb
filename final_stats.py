"""Run this ONLY for the final full-data evaluation.

Compares two models (model_a vs model_b) on TEST metrics across seeds 42, 43, 44:
- Per-seed test balanced accuracy
- Paired t-test (scipy.stats.ttest_rel) on per-seed BA
- Paired bootstrap 95% CI (1000 resamples, fixed seed=42) of BA difference
- McNemar's test on paired correct/incorrect predictions
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score

BOOTSTRAP_SEED = 42
N_BOOT = 1000


def load_run(runs_dir, model_prefix, seed):
    run_dir = os.path.join(runs_dir, f"{model_prefix}_seed{seed}")
    metrics_path = os.path.join(run_dir, "metrics.json")
    preds_path = os.path.join(run_dir, "test_predictions.csv")
    if not os.path.isfile(metrics_path):
        raise FileNotFoundError(f"Missing metrics.json: {metrics_path}")
    if not os.path.isfile(preds_path):
        raise FileNotFoundError(f"Missing test_predictions.csv: {preds_path}")

    with open(metrics_path) as f:
        metrics = json.load(f)
    ba = float(metrics["test"]["balanced_accuracy"])
    preds_df = pd.read_csv(preds_path)
    return ba, preds_df


def mcnemar_test(correct_a, correct_b):
    """Exact binomial McNemar test + continuity-corrected chi2 on paired outcomes."""
    n01 = int(np.sum((~correct_a) & correct_b))  # A wrong, B right
    n10 = int(np.sum(correct_a & (~correct_b)))  # A right, B wrong
    n_disc = n01 + n10
    if n_disc == 0:
        return n10, n01, 1.0, 0.0
    p_exact = float(stats.binomtest(min(n10, n01), n=n_disc, p=0.5).pvalue)
    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / n_disc
    return n10, n01, p_exact, float(chi2)


def bootstrap_ba_diff(y_true, pred_a, pred_b, n_boot=N_BOOT, seed=BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ba_a = balanced_accuracy_score(y_true[idx], pred_a[idx])
        ba_b = balanced_accuracy_score(y_true[idx], pred_b[idx])
        diffs[b] = ba_a - ba_b
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)


def main():
    parser = argparse.ArgumentParser(
        description="Final statistical comparison between two models on TEST predictions."
    )
    parser.add_argument("--runs_dir", required=True, help="Directory containing run folders")
    parser.add_argument("--model_a", required=True, help="Run prefix for model A (e.g. cb1_attn_lbp_oh)")
    parser.add_argument("--model_b", required=True, help="Run prefix for model B (e.g. resnet50_rgb)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    ba_a_list, ba_b_list = [], []
    all_y, all_pa, all_pb = [], [], []

    print(f"Comparing TEST performance: {args.model_a} (A) vs {args.model_b} (B)")
    print("-" * 72)
    for s in args.seeds:
        ba_a, df_a = load_run(args.runs_dir, args.model_a, s)
        ba_b, df_b = load_run(args.runs_dir, args.model_b, s)

        if df_a["image"].tolist() != df_b["image"].tolist():
            raise ValueError(f"Test image order mismatch for seed {s}")
        if df_a["y_true"].tolist() != df_b["y_true"].tolist():
            raise ValueError(f"y_true mismatch for seed {s}")

        ba_a_list.append(ba_a)
        ba_b_list.append(ba_b)
        all_y.append(df_a["y_true"].to_numpy())
        all_pa.append(df_a["y_pred"].to_numpy())
        all_pb.append(df_b["y_pred"].to_numpy())

        print(
            f"Seed {s}: A={ba_a * 100:.2f}% | B={ba_b * 100:.2f}% | "
            f"diff (A-B)={(ba_a - ba_b) * 100:+.2f} pp"
        )

    ba_a_arr = np.asarray(ba_a_list)
    ba_b_arr = np.asarray(ba_b_list)
    t_stat, p_ttest = stats.ttest_rel(ba_a_arr, ba_b_arr)
    print("-" * 72)
    print(f"Mean BA (A): {ba_a_arr.mean() * 100:.2f}% +/- {ba_a_arr.std(ddof=1) * 100:.2f}%")
    print(f"Mean BA (B): {ba_b_arr.mean() * 100:.2f}% +/- {ba_b_arr.std(ddof=1) * 100:.2f}%")
    print(f"Paired t-test (per-seed BA, n={len(args.seeds)}): t={float(t_stat):.4f}, p={float(p_ttest):.6f}")

    # Pooled paired predictions across seeds for bootstrap CI and McNemar's test
    y_pool = np.concatenate(all_y)
    pa_pool = np.concatenate(all_pa)
    pb_pool = np.concatenate(all_pb)

    boot_mean, ci_lo, ci_hi = bootstrap_ba_diff(y_pool, pa_pool, pb_pool)
    print(
        f"Bootstrap 95% CI of BA diff (A - B, {N_BOOT} resamples, seed={BOOTSTRAP_SEED}): "
        f"mean={boot_mean * 100:+.2f} pp, 95% CI=[{ci_lo * 100:+.2f}, {ci_hi * 100:+.2f}] pp"
    )

    corr_a = (pa_pool == y_pool)
    corr_b = (pb_pool == y_pool)
    n10, n01, p_mc, chi2_mc = mcnemar_test(corr_a, corr_b)
    print(
        f"McNemar's test (paired correct/incorrect, N={len(y_pool)}): "
        f"A_only={n10}, B_only={n01}, chi2={chi2_mc:.4f}, exact_p={p_mc:.6f}"
    )


if __name__ == "__main__":
    main()
