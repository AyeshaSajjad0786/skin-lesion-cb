"""Shared settings. Everyone imports from here so values never differ."""

SEED = 42
IMG_SIZE = 224
NUM_CLASSES = 8

# ISIC 2019 classes (8 diagnostic classes used for training)
CLASS_NAMES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]

# Split (stratified, fixed forever once created)
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

# Paths (data/ and cache/ are NOT pushed to Git)
DATA_DIR = "data"
CACHE_DIR = "cache"
SPLIT_DIR = "splits"
FIG_DIR = "figures"

# ImageNet normalisation
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Texture settings (Phase 3)
LBP_P, LBP_R = 8, 1
WAVELET = "haar"
WAVELET_SIZE = 112
