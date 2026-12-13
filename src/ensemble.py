"""Equal-weight probability ensemble over train_cx / train_standalone prediction CSVs.

Input files: <runs_dir>/{arm}_{tag}_seed{seed}/{split}_predictions.csv
Columns:     image,y_true,y_pred,true_class,predicted_class,prob_<class>...
Output:      <runs_dir>/e_{tag}_seed{seed}/{split}_predictions.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from config import CLASS_NAMES  # noqa: E402

PROB_COLS = [f"prob_{c}" for c in CLASS_NAMES]
REQ_COLS = {"image", "y_true", "y_pred", "true_class", "predicted_class", *PROB_COLS}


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


def ensemble_seed(runs_dir, tag, members, seed, split, out_prefix="e"):
    dfs = []
    paths = [
        os.path.join(runs_dir, f"{m}_{tag}_seed{seed}", f"{split}_predictions.csv")
        for m in members
    ]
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
        if not np.array_equal(
            cur_sorted["y_true"].to_numpy(dtype=int),
            ref_sorted["y_true"].to_numpy(dtype=int),
        ):
            raise ValueError(
                f"Label mismatch for seed {seed} between {member_name} and {members[0]}"
            )
        cur_aligned = cur_sorted.loc[ref_order]
        aligned_probs.append(cur_aligned[PROB_COLS].to_numpy(dtype=np.float64))

    avg_probs = np.mean(aligned_probs, axis=0)
    y_true = ref_raw["y_true"].to_numpy(dtype=int)
    y_pred = avg_probs.argmax(axis=1)

    out_df = pd.DataFrame({
        "image": ref_order,
        "y_true": y_true,
        "y_pred": y_pred,
        "true_class": [CLASS_NAMES[i] for i in y_true],
        "predicted_class": [CLASS_NAMES[i] for i in y_pred],
    })
    for i, col in enumerate(PROB_COLS):
        out_df[col] = avg_probs[:, i]

    out_dir = os.path.join(runs_dir, f"{out_prefix}_{tag}_seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{split}_predictions.csv")
    out_df.to_csv(out_path, index=False)
    print(
        f"[seed {seed}] Averaged {len(members)} members ({', '.join(members)}) "
        f"-> {out_path} ({len(out_df)} rows)"
    )
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Equal-weight probability ensemble.")
    parser.add_argument("--members", nargs="+", required=True, help="Arm prefixes to ensemble")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--split", default="val")
    parser.add_argument("--runs_dir", default="runs_cx")
    parser.add_argument("--tag", choices=["sub", "full"], default="sub")
    args = parser.parse_args()

    if len(args.members) < 2:
        raise ValueError("Provide at least 2 members to ensemble.")

    for seed in args.seeds:
        ensemble_seed(args.runs_dir, args.tag, args.members, seed, args.split)


if __name__ == "__main__":
    main()
