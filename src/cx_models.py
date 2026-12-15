import timm; print(timm.list_pretrained("convnextv2_tiny*"))
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import NUM_CLASSES

BACKBONE = "convnextv2_tiny.fcmae_ft_in1k"   # check with timm.list_pretrained("convnextv2_tiny*"), then pin
# arm -> list of (timm name, out_index). A and B add their arms here.
ARMS = {
    "a0": (),
    "a": (("efficientnet_b0.ra_in1k", 3),),
    "b": (("efficientnet_b0.ra_in1k", 3), ("deit_tiny_patch16_224.fb_in1k", 11)),   # + ViT (last block)
    "n": (("efficientnet_b0.ra_in1k", 3), ("deit_tiny_patch16_224.fb_in1k", 11)),   # = B, auxiliary features shuffled
    "bctrl": (("efficientnet_b0.ra_in1k", 3), ("regnety_004.tv2_in1k", 3)),
}


NULL_ARMS = {"n": "shuffle"}

def random_like(f):
    """Noise with the same per-channel mean/std as the real features."""
    mu, sd = f.mean((0, 2, 3), keepdim=True), f.std((0, 2, 3), keepdim=True) + 1e-6
    return torch.randn_like(f) * sd + mu


def shuffle_batch(f, training):
    """Features of another sample in the batch (random offset in training, offset 1 in eval)."""
    B = f.shape[0]
    if B < 2:
        return random_like(f)
    return f.roll(int(torch.randint(1, B, (1,))) if training else 1, 0)


class AuxStream(nn.Module):
    """Frozen pretrained CNN tapped at stride 16, reduced to k channels."""
    def __init__(self, name, tap, k=32):
        super().__init__()
        self.net = timm.create_model(name, pretrained=True, features_only=True, out_indices=(tap,))
        assert self.net.feature_info.reduction() == [16], self.net.feature_info.reduction()
        for p in self.net.parameters():
            p.requires_grad = False
        self.net.eval()
        self.reduce = nn.Conv2d(self.net.feature_info.channels()[0], k, 1)
        self.null = None                      # None | "shuffle" | "random"

    def train(self, mode=True):
        super().train(mode)
        self.net.eval()                       # keep the frozen net in eval mode
        return self

    def forward(self, x, grid):
        with torch.no_grad():
            f = self.net(x)[0]
        if self.null == "shuffle":
            f = shuffle_batch(f, self.training)
        elif self.null == "random":
            f = random_like(f)
        f = self.reduce(f)
        if f.shape[-2:] != grid:
            f = F.interpolate(f, size=grid, mode="bilinear", align_corners=False)
        return f.flatten(2).transpose(1, 2)   # (B, N, k)


class BCAF(nn.Module):
    """Per-stream cross-attention, source gate over streams, residual injection."""
    def __init__(self, dim, n_streams, k=32, heads=6, gamma_init=0.1, stream_drop=0.2, gate_norm=False):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.ModuleList([nn.LayerNorm(k) for _ in range(n_streams)])
        self.attn = nn.ModuleList([nn.MultiheadAttention(dim, heads, kdim=k, vdim=k, batch_first=True)
                                   for _ in range(n_streams)])
        self.gate = nn.Linear(dim, n_streams)
        self.gate_norm = nn.LayerNorm(dim) if (gate_norm and n_streams > 1) else None
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        self.stream_drop = stream_drop
        self.last_w = None

    def forward(self, feat, toks):
        B, C, H, W = feat.shape
        q = self.norm_q(feat.flatten(2).transpose(1, 2))
        outs = []
        for i, t in enumerate(toks):
            kv = self.norm_kv[i](t)
            c, _ = self.attn[i](q, kv, kv, need_weights=False)
            if self.training and self.stream_drop > 0:
                c = c * (torch.rand(B, 1, 1, device=c.device) >= self.stream_drop).to(c.dtype)
            outs.append(c)
        pooled = feat.mean((2, 3))
        if self.gate_norm is not None:
            pooled = self.gate_norm(pooled)
        w = torch.softmax(self.gate(pooled), dim=1)        # (B, streams)
        self.last_w = w.detach()
        mix = sum(w[:, i, None, None] * o for i, o in enumerate(outs))
        return feat + self.gamma * mix.transpose(1, 2).reshape(B, C, H, W)


class ConvNeXtBCAF(nn.Module):
    def __init__(self, aux_specs=(), dropout=0.3, inject=2, k=32, gamma_init=0.1,
                 stream_drop=0.2, pretrained=True, gate_norm=False):
        super().__init__()
        self.cnx = timm.create_model(BACKBONE, pretrained=pretrained,
                                     num_classes=NUM_CLASSES, drop_rate=dropout)
        self.inject = inject
        info = self.cnx.feature_info[inject]
        assert info["reduction"] == 16, info
        self.aux = nn.ModuleList([AuxStream(n, t, k) for n, t in aux_specs])
        self.aux_heads = nn.ModuleList([nn.Linear(k, NUM_CLASSES) for _ in aux_specs])
        self.bcaf = (BCAF(info["num_chs"], len(aux_specs), k, 6, gamma_init, stream_drop, gate_norm)
                     if aux_specs else None)

    def forward(self, x):
        m, aux_logits = self.cnx, []
        f = m.stem(x)
        for i, stage in enumerate(m.stages):
            f = stage(f)
            if i == self.inject and self.bcaf is not None:
                toks = [a(x, f.shape[-2:]) for a in self.aux]
                aux_logits = [h(t.mean(1)) for h, t in zip(self.aux_heads, toks)]
                f = self.bcaf(f, toks)
        return m.forward_head(m.norm_pre(f)), aux_logits

    def set_null(self, mode, streams=None):
        """mode None/shuffle/random; streams = indices of auxiliary streams (default: all)."""
        for i, a in enumerate(self.aux):
            a.null = mode if (streams is None or i in streams) else None

    val_gate = None   # set by predict(): gate weights averaged over the whole validation set

    def stats(self):
        if self.bcaf is None:
            return {}
        s = {"gamma": float(self.bcaf.gamma)}
        w = self.val_gate
        if w is None and self.bcaf.last_w is not None:
            w = self.bcaf.last_w.float().mean(0).tolist()
        for i, v in enumerate(w or []):
            s[f"gate_{i}"] = v
        return s


def build_model(arm, **kw):
    m = ConvNeXtBCAF(aux_specs=ARMS[arm], **kw)
    if arm in NULL_ARMS:
        m.set_null(NULL_ARMS[arm])             # arm N: auxiliary features shuffled across samples
    return m


def param_groups(model, lr_backbone, lr_new, lr_gate, wd, lr_gate_w=None):
    g = {k: [] for k in ("bb_d", "bb_n", "new_d", "new_n", "gate", "gatew")}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n == "bcaf.gamma" or n.startswith("bcaf.gate"):
            g["gatew" if (lr_gate_w is not None and n != "bcaf.gamma") else "gate"].append(p)
            continue
        bb = n.startswith("cnx.") and not n.startswith("cnx.head.fc")
        g[("bb" if bb else "new") + ("_n" if p.ndim < 2 else "_d")].append(p)
    spec = {"bb_d": (lr_backbone, wd), "bb_n": (lr_backbone, 0.0), "new_d": (lr_new, wd),
            "new_n": (lr_new, 0.0), "gate": (lr_gate, 0.0), "gatew": (lr_gate_w, 0.0)}
    return [{"params": g[k], "lr": spec[k][0], "weight_decay": spec[k][1]} for k in g if g[k]]