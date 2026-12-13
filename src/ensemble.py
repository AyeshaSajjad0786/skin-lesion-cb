"""Equal-weight probability ensemble over prediction CSVs.

Input files: <preds_dir>/{arm}_seed{seed}_{split}.csv
Columns:     image,group_id,label,p0..p7
Output:      <preds_dir>/e_seed{seed}_{split}.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

PROB_COLS = [f"p{i}" for i in range(8)]
REQ_COLS = {"image", "group_id", "label", *PROB_COLS}


def load_member(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing member prediction file: {path}")
    df = pd.read_csv(path)
    missing = REQ_COLS - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    if df["image"].duplicated().any():
        dups = df.loc[df["image"].duplicated(), "image"].tolist()[:5]
        raise ValueError(f"{path} contains duplicate image IDs, e.g. {dups}")
    return df


def ensemble_seed(preds_dir, members, seed, split, out_prefix="e"):
    dfs = []
    paths = [os.path.join(preds_dir, f"{m}_seed{seed}_{split}.csv") for m in members]
    for p in paths:
        dfs.append(load_member(p))

    ref_raw = dfs[0]
    ref_order = ref_raw["image"].tolist()
    ref_sorted = ref_raw.set_index("image").sort_index()

    aligned_probs = []
    for member_name, df in zip(members, dfs):
        cur_sorted = df.set_index("image").sort_index()
        if not cur_sorted.index.equals(ref_sorted.index):
            only_ref = list(set(ref_sorted.index) - set(cur_sorted.index))[:5]
            only_cur = list(set(cur_sorted.index) - set(ref_sorted.index))[:5]
            raise ValueError(
                f"Image set mismatch for seed {seed} ({member_name} vs {members[0]}): "
                f"missing={only_ref}, extra={only_cur}"
            )
        if not np.array_equal(cur_sorted["label"].to_numpy(dtype=int), ref_sorted["label"].to_numpy(dtype=int)):
            raise ValueError(
                f"Label mismatch for seed {seed} between {member_name} and {members[0]}"
            )
        if not np.array_equal(cur_sorted["group_id"].to_numpy(), ref_sorted["group_id"].to_numpy()):
            raise ValueError(
                f"group_id mismatch for seed {seed} between {member_name} and {members[0]}"
            )
        cur_aligned = cur_sorted.loc[ref_order]
        aligned_probs.append(cur_aligned[PROB_COLS].to_numpy(dtype=np.float64))

    avg_probs = np.mean(aligned_probs, axis=0)

    out_df = pd.DataFrame({
        "image": ref_raw["image"].tolist(),
        "group_id": ref_raw["group_id"].tolist(),
        "label": ref_raw["label"].to_numpy(dtype=int),
    })
    for i, col in enumerate(PROB_COLS):
        out_df[col] = avg_probs[:, i]

    out_path = os.path.join(preds_dir, f"{out_prefix}_seed{seed}_{split}.csv")
    out_df.to_csv(out_path, index=False)
    print(f"[seed {seed}] Averaged {len(members)} members ({', '.join(members)}) -> {out_path} ({len(out_df)} rows)")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Equal-weight probability ensemble.")
    parser.add_argument("--members", nargs="+", required=True, help="Arm prefixes to ensemble")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--split", default="val")
    parser.add_argument("--preds_dir", default="preds")
    args = parser.parse_args()

    if len(args.members) < 2:
        raise ValueError("Provide at least 2 members to ensemble.")

    for seed in args.seeds:
        ensemble_seed(args.preds_dir, args.members, seed, args.split)


if __name__ == "__main__":
    main()
