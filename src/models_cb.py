"""Phase 4 (Person C): CB-CNN models.

Channel 1: ResNet-50 (ImageNet) feature channel -> 2048-d
Channel 2: LBP texture encoder                  -> 256-d
Channel 3: Wavelet (Haar) texture encoder       -> 256-d
Fusion: concatenate -> dropout -> one linear layer -> 8 classes, trained jointly.

CB-1   = ResNet-50 + LBP            (2304-d)
CB-All = ResNet-50 + LBP + wavelet  (2560-d)

Models take keyword inputs that match the keys returned by JointTextureDataset:
    logits = model(**inputs)       # inputs = {"rgb": ..., "lbp": ..., "wavelet": ...}
"""
import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

from config import NUM_CLASSES


class TextureEncoder(nn.Module):
    """4 x (Conv3x3-BN-ReLU-MaxPool) with 32/64/128/256 filters, then global
    average pooling -> 256-d vector. About 0.39M parameters for 1 input channel."""

    def __init__(self, in_ch, widths=(32, 64, 128, 256)):
        super().__init__()
        layers, prev = [], in_ch
        for w in widths:
            layers += [nn.Conv2d(prev, w, 3, padding=1, bias=False),
                       nn.BatchNorm2d(w), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            prev = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = widths[-1]

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)


def make_resnet_backbone(pretrained=True):
    """ResNet-50 up to global average pooling (2048-d). Use the SAME weights as
    the baseline (IMAGENET1K_V1 here) so the comparison is fair."""
    weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet50(weights=weights)
    model.fc = nn.Identity()
    return model


class CBCNN(nn.Module):
    def __init__(self, use_lbp=True, use_wavelet=False, dropout=0.3,
                 pretrained=True, num_classes=NUM_CLASSES):
        super().__init__()
        self.backbone = make_resnet_backbone(pretrained)          # Channel 1
        self.lbp_enc = TextureEncoder(1) if use_lbp else None      # Channel 2
        self.wav_enc = TextureEncoder(3) if use_wavelet else None  # Channel 3
        feat_dim = 2048 + 256 * (int(use_lbp) + int(use_wavelet))
        self.feat_dim = feat_dim
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, rgb, lbp=None, wavelet=None):
        feats = [self.backbone(rgb)]
        if self.lbp_enc is not None:
            feats.append(self.lbp_enc(lbp))
        if self.wav_enc is not None:
            feats.append(self.wav_enc(wavelet))
        return self.fc(self.dropout(torch.cat(feats, dim=1)))


class TextureClassifier(nn.Module):
    """Texture-only model for the ensemble control (E1: 'lbp', E2: 'wavelet')."""

    def __init__(self, channel="lbp", dropout=0.3, num_classes=NUM_CLASSES):
        super().__init__()
        assert channel in ("lbp", "wavelet")
        self.channel = channel
        self.encoder = TextureEncoder(1 if channel == "lbp" else 3)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.encoder.out_dim, num_classes)

    def forward(self, **inputs):
        return self.fc(self.dropout(self.encoder(inputs[self.channel])))


def build_cb1(**kw):
    return CBCNN(use_lbp=True, use_wavelet=False, **kw)


def build_cb_all(**kw):
    return CBCNN(use_lbp=True, use_wavelet=True, **kw)


def param_groups(model, lr_backbone=1e-4, lr_new=1e-3, weight_decay=1e-4):
    """Two learning rates: small for pretrained ResNet, larger for new layers.
    Use with torch.optim.AdamW(param_groups(model), ...)."""
    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    new_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    return [
        {"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay},
        {"params": new_params, "lr": lr_new, "weight_decay": weight_decay},
    ]


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    # Shape test on random tensors (no data needed)
    rgb = torch.randn(2, 3, 224, 224)
    lbp = torch.rand(2, 1, 224, 224)
    wav = torch.rand(2, 3, 112, 112) * 2 - 1
    for name, model in [("CB-1", build_cb1(pretrained=False)),
                        ("CB-All", build_cb_all(pretrained=False))]:
        out = model(rgb=rgb, lbp=lbp, wavelet=wav)
        total, _ = count_params(model)
        print(f"{name}: feat_dim={model.feat_dim}, logits={tuple(out.shape)}, params={total/1e6:.2f}M")
    for ch in ("lbp", "wavelet"):
        m = TextureClassifier(ch)
        out = m(lbp=lbp, wavelet=wav)
        print(f"texture-only ({ch}): logits={tuple(out.shape)}, params={count_params(m)[0]/1e6:.3f}M")