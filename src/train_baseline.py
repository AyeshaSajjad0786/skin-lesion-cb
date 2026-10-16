"""Phase 2 (Person B): ResNet-50 baseline.

TODO:
- ResNet-50 (ImageNet weights), last layer -> 8 outputs, fine-tune all layers
- Shared training recipe, class-weighted cross-entropy
- Best epoch chosen on validation balanced accuracy, test set evaluated once per run
"""
from config import NUM_CLASSES, SEED  # noqa: F401


def main():
    raise NotImplementedError


if __name__ == "__main__":
    main()
