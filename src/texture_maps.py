"""Phase 3 (Person C): texture channels.

TODO:
- LBP: grayscale -> skimage local_binary_pattern (uniform, P=8, R=1), scale to 0-1
- Wavelet: pywt.dwt2 (Haar), keep 3 detail sub-bands at 112x112, normalise each
- Precompute and save once as uint8 .npy (one file per image, loaded per batch)
- Figure: original, LBP and wavelet maps for 3-4 lesions
"""
from config import LBP_P, LBP_R, WAVELET  # noqa: F401


def compute_lbp(image):
    raise NotImplementedError


def compute_wavelet(image):
    raise NotImplementedError
