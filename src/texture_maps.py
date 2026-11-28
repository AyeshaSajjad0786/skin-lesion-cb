"""Phase 3 (Person C): texture channels.

- LBP: grayscale -> skimage local_binary_pattern (uniform, P=8, R=1), scaled to 0-1
- Wavelet: pywt.dwt2 (Haar), 3 detail sub-bands (H, V, D) at 112x112, each normalised
- Precomputed once and saved as uint8 .npy, one file per image:
    cache/texture/lbp/<image>.npy       (224, 224)      uint8
    cache/texture/wavelet/<image>.npy   (3, 112, 112)   uint8
- JointTextureDataset: same CSV / PNG-cache / ImageNet-normalisation logic as the
  baseline, plus the texture maps. Flips and rotations are applied to RGB and
  texture maps together; colour jitter is applied to RGB only.

Usage (run from the REPO ROOT, not from src/, because paths like "cache" and
"splits" in config.py are relative to where you run the command; the image cache
must already be at cache/img224):
    python src/texture_maps.py --limit 200   # quick test on ~200 images
    python src/texture_maps.py               # all images in train/val/test CSVs
    python src/texture_maps.py --figure      # figure for 4 lesions
"""
import argparse
import os
import random

import numpy as np
import pandas as pd
import pywt
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import local_binary_pattern

from config import (CACHE_DIR, FIG_DIR, IMAGENET_MEAN, IMAGENET_STD, LBP_P,
                    LBP_R, SPLIT_DIR, WAVELET, WAVELET_SIZE)

IMG_DIR = os.path.join(CACHE_DIR, "img224")
LBP_DIR = os.path.join(CACHE_DIR, "texture", "lbp")
WAV_DIR = os.path.join(CACHE_DIR, "texture", "wavelet")


# --------------------------------------------------------------------------
# Texture computation
# --------------------------------------------------------------------------
def _gray01(image):
    """RGB uint8 (H, W, 3) -> float grayscale in 0-1."""
    return rgb2gray(image).astype(np.float32)


def compute_lbp(image):
    """image: RGB uint8 (H, W, 3). Returns float32 (H, W) in 0-1.

    Uniform LBP with P=8 gives codes 0..P+1 (0..9), divided by P+1.
    """
    gray = np.round(_gray01(image) * 255).astype(np.uint8)
    lbp = local_binary_pattern(gray, LBP_P, LBP_R, method="uniform")
    return (lbp / (LBP_P + 1)).astype(np.float32)


def compute_wavelet(image):
    """image: RGB uint8 (H, W, 3). Returns float32 (3, 112, 112) in [-1, 1].

    Haar dwt2 detail bands (horizontal, vertical, diagonal). Each band is divided
    by its own 99th percentile of |value| (per image) and clipped to [-1, 1], so
    the maps keep their contrast after uint8 storage.
    """
    gray = _gray01(image)
    _, (ch, cv, cd) = pywt.dwt2(gray, WAVELET)
    bands = []
    for band in (ch, cv, cd):
        assert band.shape == (WAVELET_SIZE, WAVELET_SIZE), band.shape
        scale = max(float(np.percentile(np.abs(band), 99)), 1e-6)
        bands.append(np.clip(band / scale, -1.0, 1.0))
    return np.stack(bands).astype(np.float32)


# uint8 storage helpers -----------------------------------------------------
def lbp_to_uint8(x):
    return np.round(x * 255).astype(np.uint8)


def lbp_from_uint8(x):
    return x.astype(np.float32) / 255.0


def wavelet_to_uint8(x):
    return np.round((x + 1.0) / 2.0 * 255).astype(np.uint8)


def wavelet_from_uint8(x):
    return x.astype(np.float32) / 255.0 * 2.0 - 1.0


# --------------------------------------------------------------------------
# Precompute
# --------------------------------------------------------------------------
def _load_rgb(name):
    return np.array(Image.open(os.path.join(IMG_DIR, f"{name}.png")).convert("RGB"))


def precompute(limit=None, overwrite=False):
    """Compute and save LBP + wavelet maps for every image in the split CSVs."""
    names = []
    for split in ("train", "val", "test"):
        names += pd.read_csv(os.path.join(SPLIT_DIR, f"{split}.csv"))["image"].tolist()
    names = sorted(set(names))
    if limit:
        names = random.Random(0).sample(names, min(limit, len(names)))
    os.makedirs(LBP_DIR, exist_ok=True)
    os.makedirs(WAV_DIR, exist_ok=True)
    try:
        from tqdm import tqdm
        names_iter = tqdm(names)
    except ImportError:
        names_iter = names
    done = 0
    for name in names_iter:
        lbp_path = os.path.join(LBP_DIR, f"{name}.npy")
        wav_path = os.path.join(WAV_DIR, f"{name}.npy")
        if not overwrite and os.path.exists(lbp_path) and os.path.exists(wav_path):
            continue
        rgb = _load_rgb(name)
        np.save(lbp_path, lbp_to_uint8(compute_lbp(rgb)))
        np.save(wav_path, wavelet_to_uint8(compute_wavelet(rgb)))
        done += 1
    print(f"Computed {done} new maps ({len(names)} images considered) -> {os.path.join(CACHE_DIR, 'texture')}")


# --------------------------------------------------------------------------
# Figure: original, LBP, wavelet maps
# --------------------------------------------------------------------------
def make_figure(n=4, out_path=None, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(os.path.join(SPLIT_DIR, "train.csv"))
    # one lesion from each of n different classes
    rng = random.Random(seed)
    labels = sorted(df["label_name"].unique())
    rng.shuffle(labels)
    rows = [df[df["label_name"] == lab].sample(1, random_state=seed).iloc[0] for lab in labels[:n]]

    titles = ["Original", "LBP", "Wavelet H", "Wavelet V", "Wavelet D"]
    fig, axes = plt.subplots(len(rows), 5, figsize=(12, 2.5 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, row in enumerate(rows):
        rgb = _load_rgb(row["image"])
        lbp = compute_lbp(rgb)
        wav = compute_wavelet(rgb)
        panels = [rgb, lbp, wav[0], wav[1], wav[2]]
        for c, panel in enumerate(panels):
            ax = axes[r, c]
            if c == 0:
                ax.imshow(panel)
            elif c == 1:
                ax.imshow(panel, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(panel, cmap="gray", vmin=-1, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c])
        axes[r, 0].set_ylabel(row["label_name"])
    fig.tight_layout()
    out_path = out_path or os.path.join(FIG_DIR, "texture_examples.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    print("Saved", out_path)


# --------------------------------------------------------------------------
# Joint dataset (torch)
# --------------------------------------------------------------------------
import torch  # noqa: E402
import torchvision.transforms as T  # noqa: E402
import torchvision.transforms.functional as TF  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402



class JointAugment:
    """
    Apply identical geometric transformations to RGB and LBP.
    Recompute Haar wavelet features from geometrically transformed RGB.

    Color jitter is applied to RGB only, after wavelet computation.
    """

    def __init__(
        self,
        jitter=(0.1, 0.1, 0.1, 0.02),
        recompute_wavelet=False,
        return_rgb=True
    ):
        self.jitter = T.ColorJitter(*jitter)
        self.recompute_wavelet = recompute_wavelet
        self.return_rgb = return_rgb

    def __call__(self, sample):
        do_h = random.random() < 0.5
        do_v = random.random() < 0.5
        angle = random.uniform(0.0, 360.0)

        out = {}

        # Apply the SAME geometric transformation to RGB and LBP.
        for key, x in sample.items():

            if key == "rgb":
                interp = T.InterpolationMode.BILINEAR
            else:
                interp = T.InterpolationMode.NEAREST

            if do_h:
                x = TF.hflip(x)

            if do_v:
                x = TF.vflip(x)

            x = TF.rotate(
                x,
                angle,
                interpolation=interp
            )

            out[key] = x

        # Recompute wavelet features from transformed RGB.
        if self.recompute_wavelet:

            if "rgb" not in out:
                raise ValueError(
                    "RGB is required to recompute wavelet features."
                )

            rgb_np = (
                out["rgb"]
                .clamp(0, 1)
                .permute(1, 2, 0)
                .numpy() * 255
            ).round().astype(np.uint8)

            wav = compute_wavelet(rgb_np)

            # Match the precision and range of the saved uint8 maps.
            wav = wavelet_from_uint8(wavelet_to_uint8(wav))

            out["wavelet"] = torch.from_numpy(wav.copy()).float()

        # Color jitter must NOT affect the wavelet calculation.
        if "rgb" in out:
            out["rgb"] = self.jitter(out["rgb"])

        # For wavelet-only models, RGB is needed internally
        # but should not be passed to the model.
        if not self.return_rgb:
            out.pop("rgb", None)

        return out




class JointTextureDataset(Dataset):
    """
    Returns the requested model inputs.

    During training:
      - RGB is loaded whenever needed.
      - LBP uses its existing precomputed map.
      - Wavelet is recomputed from augmented RGB.

    During validation/testing:
      - Existing precomputed LBP and wavelet maps are loaded.
      - No augmentation is applied.
    """

    def __init__(
        self,
        csv_path,
        channels=("rgb", "lbp"),
        train=False,
        limit=None
    ):
        df = pd.read_csv(csv_path)

        if limit:
            df = df.sample(min(limit, len(df)), random_state=0)

        self.names = df["image"].tolist()
        self.labels = df["label"].astype(int).tolist()

        self.channels = tuple(channels)
        self.train = train

        self.want_rgb = "rgb" in self.channels

        # RGB is also needed internally to recompute wavelets.
        self.need_rgb = (
            self.want_rgb or
            (train and "wavelet" in self.channels)
        )

        self.recompute_wavelet = (
            train and "wavelet" in self.channels
        )

        self.aug = (
            JointAugment(
                recompute_wavelet=self.recompute_wavelet,
                return_rgb=self.want_rgb
            )
            if train else None
        )

        self.normalize = T.Normalize(
            IMAGENET_MEAN,
            IMAGENET_STD
        )

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        sample = {}

        # Load RGB if requested or needed for wavelet recomputation.
        if self.need_rgb:
            rgb = _load_rgb(name)

            sample["rgb"] = (
                torch.from_numpy(rgb.copy())
                .permute(2, 0, 1)
                .float() / 255.0
            )

        # Use the existing precomputed LBP map.
        if "lbp" in self.channels:
            lbp = lbp_from_uint8(
                np.load(
                    os.path.join(LBP_DIR, f"{name}.npy")
                )
            )

            sample["lbp"] = torch.from_numpy(
                lbp.copy()
            ).unsqueeze(0)

        # Validation/testing use the existing wavelet maps.
        # Training recomputes them inside JointAugment.
        if "wavelet" in self.channels and not self.recompute_wavelet:
            wav = wavelet_from_uint8(
                np.load(
                    os.path.join(WAV_DIR, f"{name}.npy")
                )
            )

            sample["wavelet"] = torch.from_numpy(
                wav.copy()
            )

        # Augmentation and on-the-fly wavelet recomputation.
        if self.aug is not None:
            sample = self.aug(sample)

        # Normalize RGB only.
        if "rgb" in sample:
            sample["rgb"] = self.normalize(sample["rgb"])

        return sample, self.labels[i]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    if args.figure:
        make_figure(
            n=8,
            seed=1,
            out_path=os.path.join(FIG_DIR, "texture_examples_8classes.png")
        )
    else:
        precompute(limit=args.limit, overwrite=args.overwrite)