"""Phase 4 (Person C): CB-CNN models.

Channel 1: ResNet-50 (ImageNet) feature channel -> 2048-d
Channel 2: LBP texture encoder                  -> 256-d
Channel 3: Wavelet (Haar) texture encoder       -> 256-d
Fusion: concatenate -> [optional gate] -> dropout -> one linear layer -> 8 classes,
        trained jointly.

CB-1   = ResNet-50 + LBP            (2304-d)
CB-All = ResNet-50 + LBP + wavelet  (2560-d)

fusion="concat" : plain concatenation (the original CB model).
fusion="gated"  : concatenation followed by a learned channel gate. The gate looks
                  at ALL channels of the image at once and outputs a 0-1 weight per
                  feature, so useless or noisy features (e.g. texture reacting to
                  hair) can be turned down before the classifier sees them.

Models take keyword inputs that match the keys returned by JointTextureDataset:
    logits = model(**inputs)       # inputs = {"rgb": ..., "lbp": ..., "wavelet": ...}
"""
import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

from config import NUM_CLASSES, LBP_P

class LBPOneHot(nn.Module):
    """Stored LBP map is code/(P+1) in 0..1. Recover the code (0..9) and one-hot it -> 10 channels."""
    def __init__(self):
        super().__init__()
        self.n_codes = LBP_P + 2          # 10 for P=8
        self.scale = LBP_P + 1            # 9

    def forward(self, x):
        code = torch.round(x.float() * self.scale).long().clamp_(0, self.n_codes - 1).squeeze(1)
        return nn.functional.one_hot(code, self.n_codes).permute(0, 3, 1, 2).contiguous().float()
    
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


class GatedFusion(nn.Module):
    """Squeeze-and-excitation style gate on the concatenated feature vector.

    gate = sigmoid(W2 * relu(W1 * x)),  output = x * gate

    - The gate is computed per image from all channels together, so it can decide
      how much to trust each channel for THIS image.
    - W2 starts at zero and its bias at +2, so every gate starts near 0.88 and the
      model begins close to plain concatenation; training then learns what to
      turn down.
    - last_gate keeps the most recent gate values (detached) for analysis.
    """

    def __init__(self, dim, reduction=16, gate_bias=2.0):
        super().__init__()
        hidden = max(dim // reduction, 16)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, gate_bias)
        self.last_gate = None

    def forward(self, x):
        gate = torch.sigmoid(self.fc2(torch.relu(self.fc1(x))))
        self.last_gate = gate.detach()
        return x * gate


def make_resnet_backbone(pretrained=True):
    """ResNet-50 up to global average pooling (2048-d)."""
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)
    model.fc = nn.Identity()
    return model


class CBCNN(nn.Module):
    def __init__(self, use_lbp=True, use_wavelet=False, dropout=0.3,
                 pretrained=True, num_classes=NUM_CLASSES, fusion="concat",lbp_onehot=False):
        super().__init__()
        assert fusion in ("concat", "gated"), fusion
        self.fusion = fusion
        self.backbone = make_resnet_backbone(pretrained)          # Channel 1
        self.lbp_prep = LBPOneHot() if (use_lbp and lbp_onehot) else nn.Identity()
        self.lbp_enc = TextureEncoder(LBP_P + 2 if lbp_onehot else 1) if use_lbp else None      # Channel 2
        self.wav_enc = TextureEncoder(3) if use_wavelet else None  # Channel 3
        feat_dim = 2048 + 256 * (int(use_lbp) + int(use_wavelet))
        self.feat_dim = feat_dim
        self.gate = GatedFusion(feat_dim) if fusion == "gated" else None
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, rgb, lbp=None, wavelet=None):
        feats = [self.backbone(rgb)]
        if self.lbp_enc is not None:
            feats.append(self.lbp_enc(self.lbp_prep(lbp)))
        if self.wav_enc is not None:
            feats.append(self.wav_enc(wavelet))
        x = torch.cat(feats, dim=1)
        if self.gate is not None:
            x = self.gate(x)
        return self.fc(self.dropout(x))

    def branch_gate_means(self):
        """Mean gate value per channel from the last forward pass (gated fusion
        only), e.g. {'resnet': 0.91, 'lbp': 0.62}. Returns None otherwise."""
        if self.gate is None or self.gate.last_gate is None:
            return None
        g = self.gate.last_gate.float().mean(0)
        names, dims = ["resnet"], [2048]
        if self.lbp_enc is not None:
            names.append("lbp"); dims.append(256)
        if self.wav_enc is not None:
            names.append("wavelet"); dims.append(256)
        out, i = {}, 0
        for n, d in zip(names, dims):
            out[n] = float(g[i:i + d].mean())
            i += d
        return out


class TextureClassifier(nn.Module):
    """Texture-only model for the ensemble control (E1: 'lbp', E2: 'wavelet')."""

    def __init__(self, channel="lbp", dropout=0.3, num_classes=NUM_CLASSES, lbp_onehot=False):
        super().__init__()
        assert channel in ("lbp", "wavelet")
        self.channel = channel
        onehot = lbp_onehot and channel == "lbp"
        self.prep = LBPOneHot() if onehot else nn.Identity()
        self.encoder = TextureEncoder((LBP_P + 2 if onehot else 1) if channel == "lbp" else 3)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.encoder.out_dim, num_classes)

    def forward(self, **inputs):
        return self.fc(self.dropout(self.encoder(self.prep(inputs[self.channel]))))


def build_cb1(**kw):
    return CBCNN(use_lbp=True, use_wavelet=False, **kw)


def build_cb_all(**kw):
    return CBCNN(use_lbp=True, use_wavelet=True, **kw)


def param_groups(model, lr_backbone=1e-4, lr_new=1e-3, weight_decay=1e-4):
    """Two learning rates: small for pretrained ResNet, larger for new layers
    (texture encoders, gate, fusion layer).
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
    for fusion in ("concat", "gated"):
        for name, model in [("CB-1", build_cb1(pretrained=False, fusion=fusion)),
                            ("CB-All", build_cb_all(pretrained=False, fusion=fusion))]:
            out = model(rgb=rgb, lbp=lbp, wavelet=wav)
            total, _ = count_params(model)
            print(f"{name} [{fusion}]: feat_dim={model.feat_dim}, logits={tuple(out.shape)}, "
                  f"params={total/1e6:.2f}M, gates={model.branch_gate_means()}")
    for ch in ("lbp", "wavelet"):
        m = TextureClassifier(ch)
        out = m(lbp=lbp, wavelet=wav)
        print(f"texture-only ({ch}): logits={tuple(out.shape)}, params={count_params(m)[0]/1e6:.3f}M")