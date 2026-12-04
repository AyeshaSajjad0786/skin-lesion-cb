"""Mid-level cross-attention fusion: ResNet-50 (layer3) attends to LBP features.

RGB feature map after layer3 : (B, 1024, 14, 14)   -> queries
LBP encoder feature map      : (B,  256, 14, 14)   -> keys / values
Fused map goes through layer4 -> avgpool -> dropout -> fc (2048 -> 8).

gamma starts at 0, so at step 0 the model behaves exactly like plain ResNet-50.
The model keeps `self.backbone` so param_groups() in models_cb.py still works
(backbone = LR 1e-4, encoder + attention + fc = LR 1e-3).
"""
import torch
import torch.nn as nn

from config import NUM_CLASSES, LBP_P
from models_cb import LBPOneHot, TextureEncoder, make_resnet_backbone


class CrossAttention(nn.Module):
    def __init__(self, rgb_ch=1024, tex_ch=256, dim=256, heads=4, tokens=196):
        super().__init__()
        self.q = nn.Conv2d(rgb_ch, dim, 1)
        self.kv = nn.Conv2d(tex_ch, dim, 1)
        self.pos = nn.Parameter(torch.zeros(1, tokens, dim))   # position info (14x14 = 196)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.out = nn.Linear(dim, rgb_ch)
        self.gamma = nn.Parameter(torch.zeros(1))              # residual gate, starts at 0

    def forward(self, rgb_map, tex_map):
        B, C, H, W = rgb_map.shape
        q = self.q(rgb_map).flatten(2).transpose(1, 2) + self.pos
        kv = self.kv(tex_map).flatten(2).transpose(1, 2) + self.pos
        a, _ = self.attn(self.norm(q), kv, kv, need_weights=False)
        a = self.out(a).transpose(1, 2).reshape(B, C, H, W)
        return rgb_map + self.gamma * a


class CBCNNAttn(nn.Module):
    def __init__(self, dropout=0.3, pretrained=True, num_classes=NUM_CLASSES, lbp_onehot=True):
        super().__init__()
        self.backbone = make_resnet_backbone(pretrained)
        # same LBP input as the team's CB-1: one-hot (10 channels) or scalar (1 channel)
        self.lbp_prep = LBPOneHot() if lbp_onehot else nn.Identity()
        self.lbp_enc = TextureEncoder(LBP_P + 2 if lbp_onehot else 1)
        self.attn = CrossAttention()
        self.feat_dim = 2048
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, rgb, lbp=None, wavelet=None):
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(rgb))))
        x = b.layer3(b.layer2(b.layer1(x)))          # (B, 1024, 14, 14)
        t = self.lbp_enc.features(self.lbp_prep(lbp))  # (B, 256, 14, 14)
        x = self.attn(x, t)
        x = b.layer4(x)
        x = torch.flatten(b.avgpool(x), 1)
        return self.fc(self.dropout(x))


def build_cb1_attn(**kw):
    return CBCNNAttn(**kw)


if __name__ == "__main__":
    from models_cb import count_params
    for oh in (True, False):
        m = build_cb1_attn(pretrained=False, lbp_onehot=oh)
        out = m(rgb=torch.randn(2, 3, 224, 224), lbp=torch.rand(2, 1, 224, 224))
        print("onehot", oh, "logits", tuple(out.shape), "params %.2fM" % (count_params(m)[0] / 1e6))
