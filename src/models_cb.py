"""Phase 4 (Person C): Channel-Boosted models.

Branch A: ResNet-50 up to global average pooling -> 2048-d
Branch B: small CNN (4 x Conv-BN-ReLU-MaxPool, 32/64/128/256) + GAP -> 256-d, < 1M params
Fusion: concatenate -> dropout -> linear to 8 classes

CB-1   = Branch A + LBP encoder             (2304-d)
CB-All = Branch A + LBP + wavelet encoders  (2560-d)

TODO: implement, then train jointly with a smaller LR for ResNet, larger LR for new layers.
"""
from config import NUM_CLASSES  # noqa: F401


class TextureEncoder:
    pass


class CBModel:
    pass
