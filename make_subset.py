"""Create a fixed stratified group subset of splits/train.csv -> splits/train_subset.csv."""

import argparse
import os
import sys

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
TRAIN_CSV = os.path.join("splits", "train.csv")
SUBSET_CSV = os.path.join("splits", "train_subset.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fraction", type=float, default=0.25)
    args = parser.parse_args()

    if os.path.exists(SUBSET_CSV):
        print(f"{SUBSET_CSV} already exists. Refusing to overwrite.")
        sys.exit(0)

    df = pd.read_csv(TRAIN_CSV)
    n_splits = round(1.0 / args.fraction)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    _, subset_idx = next(sgkf.split(df, df["label"], df["group_id"]))

    subset_mask = df.index.isin(subset_idx)
    subset_df = df.loc[subset_mask, ["image", "label", "label_name", "group_id"]].copy()
    rest_df = df.loc[~subset_mask].copy()

    overlap = set(subset_df["group_id"]) & set(rest_df["group_id"])
    assert len(overlap) == 0, f"Group overlap between subset and rest of train: {len(overlap)}"

    subset_df.to_csv(SUBSET_CSV, index=False)

    print(f"Full train rows: {len(df)}")
    print(f"Subset rows:     {len(subset_df)} ({len(subset_df) / len(df) * 100:.2f}%)")
    print()

    full_shares = df["label_name"].value_counts(normalize=True) * 100.0
    sub_shares = subset_df["label_name"].value_counts(normalize=True) * 100.0
    table = pd.DataFrame({
        "full_count": df["label_name"].value_counts(),
        "full_pct": full_shares.round(2),
        "subset_count": subset_df["label_name"].value_counts(),
        "subset_pct": sub_shares.round(2),
    }).fillna(0)
    print(table.to_string())


if __name__ == "__main__":
    main()
