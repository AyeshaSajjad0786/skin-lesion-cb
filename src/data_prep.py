"""Phase 1 (Person A): data preparation.

TODO:
- EDA: class counts, image sizes, sample images, hair/ruler artifacts
- Stratified 70/15/15 split with SEED, saved to splits/*.csv
- Leakage check (lesion IDs or perceptual hashing), duplicates stay in one split
- Resize to 224x224 and cache on disk
- Class weights from the training set only
"""
from config import SEED, SPLIT_DIR  # noqa: F401


def main():
    raise NotImplementedError


if __name__ == "__main__":
    main()
