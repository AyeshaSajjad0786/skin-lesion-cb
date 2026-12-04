"""Collect VALIDATION results across runs/<model>_seed<N>/metrics.json.

Prints and saves validation-only summary (never reads or prints test metrics).
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Summarize validation balanced accuracy across seeds."
    )
    parser.add_argument("--runs_dir", required=True, help="Directory containing run folders")
    args = parser.parse_args()

    pattern = os.path.join(args.runs_dir, "*", "metrics.json")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No metrics.json files found matching: {pattern}")

    grouped = {}
    for path in files:
        run_folder = os.path.basename(os.path.dirname(path))
        model_name = re.sub(r"_seed\d+$", "", run_folder)
        with open(path) as f:
            data = json.load(f)
        if "best_val_balanced_accuracy" not in data:
            continue
        seed = data.get("seed", run_folder)
        val_ba_pct = float(data["best_val_balanced_accuracy"]) * 100.0
        grouped.setdefault(model_name, []).append((seed, val_ba_pct))

    if not grouped:
        raise ValueError(f"No valid metrics with best_val_balanced_accuracy found in {args.runs_dir}")

    rows = []
    for model_name in sorted(grouped):
        entries = sorted(grouped[model_name], key=lambda x: str(x[0]))
        vals = [v for _, v in entries]
        n = len(vals)
        mean_pct = float(np.mean(vals))
        std_pct = float(np.std(vals, ddof=1)) if n > 1 else float("nan")
        per_seed_str = ", ".join(f"s{s}:{v:.2f}%" for s, v in entries)
        rows.append({
            "model": model_name,
            "n_seeds": n,
            "mean_val_ba_pct": round(mean_pct, 4),
            "std_val_ba_pct": round(std_pct, 4) if n > 1 else np.nan,
            "mean_pm_std": (
                f"{mean_pct:.2f} +/- {std_pct:.2f}%"
                if n > 1
                else f"{mean_pct:.2f} +/- N/A (n=1)"
            ),
            "per_seed_values": per_seed_str,
        })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.runs_dir, "summary.csv")
    df.to_csv(out_csv, index=False)

    print(df[["model", "n_seeds", "mean_pm_std", "per_seed_values"]].to_string(index=False))
    print(f"\nSaved validation summary to: {out_csv}")


if __name__ == "__main__":
    main()
