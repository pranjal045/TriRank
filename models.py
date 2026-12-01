"""Frozen pretrained backbone + residual MLP adapters at 3 late sites + linear head.

Each architecture is expressed as an ordered list of `stages` (callables on the running
tensor). Adapters are applied after the stages listed in `adapter_after`. Everything
before the first adapter is frozen and run under no_grad (it never needs gradients),
which makes adapter training cheap.

Probe points ("sites") for circuit analysis are the adapter outputs (residual stream
after each adapter), exposed through `forward(..., hooks=...)`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class Adapter(nn.Module):
    """h = z + W_up relu(W_down z); W_up zero-init so the adapter starts as identity."""

    def __init__(self, dim, ratio=4):
        super().__init__()
        self.down = nn.Linear(dim, dim // ratio)
        self.up = nn.Linear(dim // ratio, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.hidden_hook = None  # optional fn(hidden)->hidden, used for neuron ablation

    def forward(self, z, channel_dim):
        # move channel to last
        if channel_dim == 1:  # CNN (B,C,H,W)
            x = z.permute(0, 2, 3, 1)
        else:  # tokens (B,T,C)
            x = z
        h = F.relu(self.down(x))
        if self.hidden_hook is not None:
            h = self.hidden_hook(h)
        out = x + self.up(h)
        if channel_dim == 1:
            out = out.permute(0, 3, 1, 2)
        return out


TIMM_NAMES = {
    "resnet18": "resnet18.a1_in1k",
    "resnet50": "resnet50.a1_in1k",
    "mobilenetv2": "mobilenetv2_100.ra_in1k",
    "vit_small": "vit_small_patch16_224.augreg_in21k_ft_in1k",
    "vit_base": "vit_base_patch16_224.augreg_in21k_ft_in1k",
    "convnext_tiny": "convnext_tiny.fb_in1k",
    "resnet34": "resnet34.a1_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "deit_small": "deit_small_patch16_224.fb_in1k",
    "vit_clip": "vit_base_patch16_clip_224.openai_ft_in1k",
}


class AdapterNet(nn.Module):
    def __init__(self, arch, num_classes, dropout=0.0, ratio=4, pretrained=True):
        super().__init__()
        self.arch = arch
        m = timm.create_model(TIMM_NAMES[arch], pretrained=pretrained, num_classes=0)
        self.backbone = m
        for p in m.parameters():
            p.requires_grad = False
        stages, dims = [], []
        if arch.startswith("resnet"):
            stem = nn.Sequential(m.conv1, m.bn1, m.act1, m.maxpool)
            stages = [stem, m.layer1, m.layer2, m.layer3] + list(m.layer4)
            self.channel_dim = 1
            self.pool = lambda z: z.mean((2, 3))
            d4 = m.layer4[-1].conv3.out_channels if hasattr(m.layer4[-1], "conv3") else m.layer4[-1].conv2.out_channels
            d3 = m.layer3[-1].conv3.out_channels if hasattr(m.layer3[-1], "conv3") else m.layer3[-1].conv2.out_channels
            n4 = len(m.layer4)
            # adapter sites: last 3 stages
            dims_all = [None] * (len(stages))
            dims_all[3] = d3
            for i in range(n4):
                dims_all[4 + i] = d4
            self.feat_dim = d4
        elif arch in ("mobilenetv2", "efficientnet_b0"):
            stem = nn.Sequential(m.conv_stem, m.bn1)
            blocks = [b for stage in m.blocks for b in stage]
            head = nn.Sequential(m.conv_head, m.bn2)
            stages = [stem] + blocks + [head]
            self.channel_dim = 1
            self.pool = lambda z: z.mean((2, 3))
            dims_all = [None] * len(stages)
            # last two inverted-residual blocks (160->320) + head conv (1280)
            dims_all[-3] = blocks[-2].conv_pwl.out_channels
            dims_all[-2] = blocks[-1].conv_pwl.out_channels
            dims_all[-1] = m.conv_head.out_channels
            self.feat_dim = m.conv_head.out_channels
        elif arch.startswith("vit") or arch.startswith("deit"):
            vit = m

            class Embed(nn.Module):
                def __init__(s):
                    super().__init__()

                def forward(s, x):
                    x = vit.patch_embed(x)
                    x = vit._pos_embed(x)
                    x = vit.norm_pre(x)
                    return x

            stages = [Embed()] + list(vit.blocks)
            self.channel_dim = 2
            self.pool = lambda z: z[:, 0]
            self.final_norm = vit.norm
            D = vit.embed_dim
            dims_all = [None] * len(stages)
            for b in (5, 9, 12):  # after blocks 4, 8, 11 (0-indexed) -> stage index +1
                dims_all[b] = D
            self.feat_dim = D
        elif arch.startswith("convnext"):
            stem = m.stem
            st = m.stages
            stages = [stem, st[0], st[1], st[2]] + list(st[3].blocks)
            self._cnx_down = st[3].downsample
            self.channel_dim = 1
            self.pool = lambda z: z.mean((2, 3))
            D = st[3].blocks[-1].mlp.fc2.out_features
            dims_all = [None] * len(stages)
            for i in range(len(stages) - 3, len(stages)):
                dims_all[i] = D
            self.feat_dim = D
        else:
            raise ValueError(arch)
        self.stages = nn.ModuleList(stages) if all(isinstance(s, nn.Module) for s in stages) else stages
        self.adapter_after = [i for i, d in enumerate(dims_all) if d is not None][-3:]
        self.adapters = nn.ModuleDict({str(i): Adapter(dims_all[i], ratio) for i in self.adapter_after})
        self.site_dims = [dims_all[i] for i in self.adapter_after]
        self.first_trainable = self.adapter_after[0]
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.feat_dim, num_classes)

    # ------------------------------------------------------------------
    def _stage(self, i, z):
        if self.arch.startswith("convnext") and i == 4:
            z = self._cnx_down(z)
        return self.stages[i](z)

    def prefix(self, x):
        """Frozen computation up to (and including) the first adapted stage, before its adapter."""
        with torch.no_grad():
            z = x
            for i in range(self.first_trainable + 1):
                z = self._stage(i, z)
        return z

    def suffix(self, z, start_site=0, hooks=None):
        """Run from the input of adapter `start_site` to logits.
        hooks: dict site_idx -> fn(z)->z applied to the adapter output (residual stream)."""
        feats = None
        n = len(self.stages)
        first_stage = self.adapter_after[start_site]
        for i in range(first_stage, n):
            if i != first_stage:
                z = self._stage(i, z)
            if str(i) in self.adapters:
                z = self.adapters[str(i)](z, self.channel_dim)
                s = self.adapter_after.index(i)
                if hooks is not None and s in hooks:
                    z = hooks[s](z)
        if self.channel_dim == 2:
            z = self.final_norm(z)
        feats = self.pool(z)
        logits = self.head(self.drop(feats))
        return logits, feats

    def suffix_post(self, z, site, hooks=None):
        """Run from the OUTPUT of adapter `site` (residual stream) to logits."""
        n = len(self.stages)
        start = self.adapter_after[site]
        if hooks is not None and site in hooks:
            z = hooks[site](z)
        for i in range(start + 1, n):
            z = self._stage(i, z)
            if str(i) in self.adapters:
                z = self.adapters[str(i)](z, self.channel_dim)
                s = self.adapter_after.index(i)
                if hooks is not None and s in hooks:
                    z = hooks[s](z)
        if self.channel_dim == 2:
            z = self.final_norm(z)
        feats = self.pool(z)
        return self.head(self.drop(feats)), feats

    def forward(self, x, hooks=None):
        return self.suffix(self.prefix(x), 0, hooks)

    def site_input_cache(self, x):
        """Return inputs to each adapter site (for fast per-site re-runs)."""
        cache = {}
        z = self.prefix(x)
        n = len(self.stages)
        for i in range(self.first_trainable, n):
            if i != self.first_trainable:
                z = self._stage(i, z)
            if str(i) in self.adapters:
                cache[self.adapter_after.index(i)] = z
                z = self.adapters[str(i)](z, self.channel_dim)
        return cache

    def trainable_parameters(self):
        return list(self.adapters.parameters()) + list(self.head.parameters())

    def trainable_state(self):
        return {"adapters": self.adapters.state_dict(), "head": self.head.state_dict()}

    def load_trainable(self, sd):
        self.adapters.load_state_dict(sd["adapters"])
        self.head.load_state_dict(sd["head"])

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # frozen BN stats / no dropout in backbone
        return self
