import json, os
import numpy as np, pandas as pd
from PIL import Image
from tqdm import tqdm
import imagehash
from sklearn.model_selection import StratifiedGroupKFold
from config import *

GT_CSV   = f"{DATA_DIR}/ISIC_2019_Training_GroundTruth.csv"
META_CSV = f"{DATA_DIR}/ISIC_2019_Training_Metadata.csv"

def find_images():
    # images class folders mein hain, is liye har jpg ka path dhoond lete hain
    paths = {}
    for folder, _, files in os.walk(DATA_DIR):
        for f in files:
            if f.endswith(".jpg"):
                paths[f[:-4]] = os.path.join(folder, f)
    return paths

def load_labels():
    gt = pd.read_csv(GT_CSV)
    df = gt.merge(pd.read_csv(META_CSV), on="image", how="left")
    assert len(df) == len(gt), "merge ne rows badha di (duplicate names)"
    df["label"] = df[CLASS_NAMES].values.argmax(1)
    df["label_name"] = df["label"].map(dict(enumerate(CLASS_NAMES)))
    paths = find_images()
    df["path"] = df["image"].map(paths)
    assert df["path"].notna().all(), "kuch images ka path nahi mila"
    return df

import matplotlib.pyplot as plt
import cv2

def eda(df):
    os.makedirs(FIG_DIR, exist_ok=True)
    # 1) Class distribution
    counts = df["label_name"].value_counts().reindex(CLASS_NAMES)
    ax = counts.plot(kind="bar", figsize=(7, 4), color="steelblue")
    for i, v in enumerate(counts):
        ax.text(i, v, str(v), ha="center", va="bottom")
    plt.title("ISIC 2019 class distribution"); plt.ylabel("images"); plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/class_distribution.png", dpi=200); plt.close()
    print(pd.concat([counts, (counts / counts.sum() * 100).round(1)], axis=1))

    # 2) Image sizes (sirf file header parhta hai, is liye tez hai)
    sizes = [Image.open(p).size for p in tqdm(df["path"])]
    df[["w", "h"]] = pd.DataFrame(sizes, index=df.index)
    print(df.groupby(["w", "h"]).size().sort_values(ascending=False).head(10))

    # 3) Sample images: har class ki 2
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.5))
    for j, c in enumerate(CLASS_NAMES):
        rows = df[df.label_name == c].sample(2, random_state=SEED)
        for i, (_, r) in enumerate(rows.iterrows()):
            axes[i, j].imshow(Image.open(r.path)); axes[i, j].axis("off")
            if i == 0: axes[i, j].set_title(c)
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/samples.png", dpi=150); plt.close()
    return df

def hair_score(path):
    g = cv2.cvtColor(cv2.resize(cv2.imread(path), (224, 224)), cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    return (bh > 10).mean()

def hair_examples(df, n=500):
    sample = df.sample(n, random_state=SEED).copy()
    sample["hair"] = [hair_score(p) for p in tqdm(sample["path"])]
    top = sample.sort_values("hair", ascending=False).head(8)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, (_, r) in zip(axes.ravel(), top.iterrows()):
        ax.imshow(Image.open(r.path)); ax.axis("off")
        ax.set_title(f"{r.image}\nhair {r.hair:.2f}", fontsize=8)
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/hair_examples.png", dpi=150); plt.close()

def browse_for_rulers(df, seed=1, n=24):
    # 24 random images naam ke saath dikhata hai, tum ruler/dark border wali chunte ho
    s = df.sample(n, random_state=seed)
    fig, axes = plt.subplots(4, 6, figsize=(18, 12))
    for ax, (_, r) in zip(axes.ravel(), s.iterrows()):
        ax.imshow(Image.open(r.path)); ax.axis("off"); ax.set_title(r.image, fontsize=8)
    plt.tight_layout(); plt.show()

def ruler_examples(df, names):
    sub = df[df["image"].isin(names)]
    fig, axes = plt.subplots(1, len(sub), figsize=(3 * len(sub), 3.4), squeeze=False)
    for ax, (_, r) in zip(axes[0], sub.iterrows()):
        ax.imshow(Image.open(r.path)); ax.axis("off"); ax.set_title(r.image, fontsize=8)
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/ruler_examples.png", dpi=150); plt.close()

def phash_all(df):
    cache = f"{CACHE_DIR}/phash.npy"
    if os.path.exists(cache):
        return np.load(cache)
    os.makedirs(CACHE_DIR, exist_ok=True)
    hs = []
    for p in tqdm(df["path"]):
        img = Image.open(p); img.draft("RGB", (160, 160))   # tez decode
        hs.append(int(str(imagehash.phash(img.convert("RGB"))), 16))
    h = np.array(hs, dtype=np.uint64)
    np.save(cache, h)
    return h

POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def near_duplicate_pairs(h, thr=6, chunk=200):
    pairs = []
    for s in tqdm(range(0, len(h), chunk)):
        x = h[s:s + chunk, None] ^ h[None, :]
        d = POP[x.view(np.uint8).reshape(x.shape[0], x.shape[1], 8)].sum(-1)
        ii, jj = np.where(d <= thr)
        pairs += [(i, j) for i, j in zip(ii + s, jj) if i < j]
    return pairs

def build_groups(df, pairs):
    df = df.reset_index(drop=True)
    parent = list(range(len(df)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i, j in pairs:
        parent[find(i)] = find(j)
    for _, idx in df.groupby("lesion_id").indices.items():   # same lesion_id -> same group
        for k in idx[1:]:
            parent[find(idx[0])] = find(k)
    df["group_id"] = [find(i) for i in range(len(df))]
    return df

def show_pairs(df, pairs, n=8, seed=SEED):
    rng = np.random.default_rng(seed)
    pick = [pairs[k] for k in rng.choice(len(pairs), size=min(n, len(pairs)), replace=False)]
    fig, axes = plt.subplots(len(pick), 2, figsize=(6, 3 * len(pick)), squeeze=False)
    for r, (i, j) in enumerate(pick):
        for c, k in enumerate((i, j)):
            axes[r, c].imshow(Image.open(df.path.iloc[k])); axes[r, c].axis("off")
            axes[r, c].set_title(f"{df.image.iloc[k]}\n{df.label_name.iloc[k]}", fontsize=7)
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/hash_pairs.png", dpi=130); plt.show()

def make_split(df):
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    fold = np.zeros(len(df), int)
    for k, (_, idx) in enumerate(sgkf.split(df, df["label"], df["group_id"])):
        fold[idx] = k
    df["split"] = np.where(fold < 14, "train", np.where(fold < 17, "val", "test"))
    os.makedirs(SPLIT_DIR, exist_ok=True)
    for s in ["train", "val", "test"]:
        df[df.split == s][["image", "label", "label_name", "group_id"]].to_csv(f"{SPLIT_DIR}/{s}.csv", index=False)
    return df

def verify_split():
    tr, va, te = [pd.read_csv(f"{SPLIT_DIR}/{s}.csv") for s in ("train", "val", "test")]
    assert not set(tr.group_id) & set(va.group_id)
    assert not set(tr.group_id) & set(te.group_id)
    assert not set(va.group_id) & set(te.group_id)
    n = len(tr) + len(va) + len(te)
    print("sizes:", len(tr), len(va), len(te))
    print("percent:", round(len(tr)/n*100, 1), round(len(va)/n*100, 1), round(len(te)/n*100, 1))
    print(pd.concat({"train": tr.label_name.value_counts(normalize=True),
                     "val": va.label_name.value_counts(normalize=True),
                     "test": te.label_name.value_counts(normalize=True)}, axis=1).round(3))
    # report ke liye: har split mein class counts
    table = pd.concat({"train": tr.label_name.value_counts(),
                       "val": va.label_name.value_counts(),
                       "test": te.label_name.value_counts()}, axis=1).reindex(CLASS_NAMES)
    table["total"] = table.sum(axis=1)
    table.loc["TOTAL"] = table.sum()
    print(table)
    table.to_csv(f"{SPLIT_DIR}/split_class_counts.csv")

def cache_images(df):
    out_dir = f"{CACHE_DIR}/img224"
    os.makedirs(out_dir, exist_ok=True)
    for name, path in tqdm(zip(df["image"], df["path"]), total=len(df)):
        out = f"{out_dir}/{name}.png"
        if os.path.exists(out):
            continue  # resume support: skip images that are already cached
        img = Image.open(path).convert("RGB")
        # direct resize (squash), no cropping, so no part of the lesion is cut off
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        # PNG is lossless, so no JPEG compression noise is added
        img.save(out)

def class_weights(train_df):
    # count images per class index (0..7), using the train split only
    counts = train_df["label"].value_counts().reindex(range(NUM_CLASSES)).values
    # same formula as sklearn "balanced": total / (n_classes * count)
    w = counts.sum() / (NUM_CLASSES * counts)
    os.makedirs(SPLIT_DIR, exist_ok=True)
    with open(f"{SPLIT_DIR}/class_weights.json", "w") as f:
        json.dump({"class_names": CLASS_NAMES,
                   "counts": counts.tolist(),
                   "weights": w.tolist()}, f, indent=2)
    return counts, w

def class_weights(train_df):
    # count images per class index (0..7), using the train split only
    counts = train_df["label"].value_counts().reindex(range(NUM_CLASSES)).values
    # same formula as sklearn "balanced": total / (n_classes * count)
    w = counts.sum() / (NUM_CLASSES * counts)
    os.makedirs(SPLIT_DIR, exist_ok=True)
    with open(f"{SPLIT_DIR}/class_weights.json", "w") as f:
        json.dump({"class_names": CLASS_NAMES,
                   "counts": counts.tolist(),
                   "weights": w.tolist()}, f, indent=2)
    return counts, w

# final perceptual-hash threshold (thr=6 chained 5,658 images into one group)
HASH_THR = 2

def main(force=False):
    # safety: the split is final and shared with teammates, so never regenerate it by accident
    if os.path.exists(f"{SPLIT_DIR}/train.csv") and not force:
        print("Splits already exist. Not overwriting. Use main(force=True) only if you really must.")
        return
    df = load_labels()
    df = eda(df)
    h = phash_all(df)
    pairs = near_duplicate_pairs(h, thr=HASH_THR)
    print("near-duplicate pairs:", len(pairs))
    df = build_groups(df, pairs)
    print("groups with >1 image:", (df.groupby("group_id").size() > 1).sum())
    df = make_split(df)
    verify_split()
    class_weights(df[df.split == "train"])
    cache_images(df)

if __name__ == "__main__":
    main()
