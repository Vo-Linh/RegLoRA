"""DINOv3-SAT ViT-L/16 encoder + LoRA + Feature2Pyramid neck + UPerNet decoder."""
import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import UperNetConfig
from transformers.models.upernet.modeling_upernet import UperNetHead

# normalisation statistics of the DINOv3 SAT-493M checkpoint
SAT_MEAN = (0.430, 0.411, 0.296)
SAT_STD = (0.213, 0.156, 0.143)


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen, A ~ Kaiming-uniform and B = 0 at init."""

    def __init__(self, lin: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.lin = lin
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.empty(rank, lin.in_features))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(lin.out_features, rank))

    def forward(self, x):
        return self.lin(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


class Neck(nn.Module):
    """Feature2Pyramid (BEiT / ViT UPerNet) with a LayerNorm per level: x4, x2, x1, x0.5 of the 1/16 token grid."""

    def __init__(self, c: int):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(c) for _ in range(4)])
        self.up4 = nn.Sequential(nn.ConvTranspose2d(c, c, 2, 2), nn.BatchNorm2d(c), nn.GELU(), nn.ConvTranspose2d(c, c, 2, 2))
        self.up2 = nn.ConvTranspose2d(c, c, 2, 2)
        self.down = nn.MaxPool2d(2, 2)

    def forward(self, f):  # f: shallow -> deep, each (B, C, h, w); returns fine -> coarse
        f = [n(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) for n, x in zip(self.norms, f)]
        return [self.up4(f[0]), self.up2(f[1]), f[2], self.down(f[3])]


class RegLoRASegmentor(nn.Module):
    """Segmentation network used for every RegLoRA experiment.

    encoder: 'lora'   frozen ViT-L + LoRA on blocks.*.(attn.qkv | attn.proj | mlp.fc1 | mlp.fc2)
             'full'   full fine-tuning of the encoder
             'frozen' frozen encoder, only neck + decoder are trained
    precision: 'fp32' | 'bf16' (the encoder runs under bf16 autocast; neck, decoder, losses stay fp32/TF32)
    """

    def __init__(self, num_classes=8, encoder='lora', rank=8, alpha=16.0, layers=(5, 11, 17, 23),
                 pretrained=None, precision='fp32', arch='vit_large_patch16_dinov3', hidden=256):
        super().__init__()
        assert encoder in ('lora', 'full', 'frozen') and precision in ('fp32', 'tf32', 'bf16')
        self.encoder, self.layers, self.precision = encoder, tuple(layers), precision
        self.bb = timm.create_model(arch, pretrained=False, num_classes=0)
        if pretrained:
            print(self.bb.load_state_dict(load_file(pretrained), strict=True))
        for p in self.bb.parameters():
            p.requires_grad = encoder == 'full'
        if encoder == 'lora':
            for blk in self.bb.blocks:
                for parent, name in ((blk.attn, 'qkv'), (blk.attn, 'proj'), (blk.mlp, 'fc1'), (blk.mlp, 'fc2')):
                    setattr(parent, name, LoRALinear(getattr(parent, name), rank, alpha))
        c = self.bb.num_features
        self.neck = Neck(c)
        cfg = UperNetConfig(hidden_size=hidden)
        cfg.num_labels = num_classes
        self.head = UperNetHead(cfg, [c] * 4)
        for m in list(self.neck.modules()) + list(self.head.modules()):
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.register_buffer('mean', torch.tensor(SAT_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(SAT_STD).view(1, 3, 1, 1), persistent=False)
        self._feats, self._prelogit = {}, None
        for i in self.layers:
            self.bb.blocks[i].register_forward_hook(lambda mod, inp, out, i=i: self._feats.__setitem__(i, out))
        self.head.classifier.register_forward_pre_hook(lambda mod, inp: setattr(self, '_prelogit', inp[0]))

    # ------------------------------------------------------------------ encoder / decoder
    def encode(self, x, grad=None):
        """x in [0, 1], (B, 3, H, W) with H, W multiples of 16 -> 4 feature maps (B, C, H/16, W/16)."""
        B, _, H, W = x.shape
        if grad is None:
            grad = self.encoder != 'frozen' and self.training
        with torch.set_grad_enabled(grad), torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.precision == 'bf16'):
            self.bb.forward_features((x - self.mean) / self.std)
        npre = self.bb.num_prefix_tokens
        f = [self._feats[i][:, npre:] for i in self.layers]
        if self.precision == 'bf16':
            f = [t.float() for t in f]
        return [t.transpose(1, 2).reshape(B, -1, H // 16, W // 16) for t in f]

    def decode(self, feats):
        return self.head(self.neck(feats))  # logits at 1/4 resolution; self._prelogit holds the 256-d feature F

    def forward(self, x):
        return F.interpolate(self.decode(self.encode(x)), size=x.shape[2:], mode='bilinear', align_corners=False)

    def train(self, mode=True):  # the ViT stays in eval mode (no dropout / drop-path), as in the geo-eval protocol
        super().train(mode)
        self.bb.eval()
        return self

    # ------------------------------------------------------------------ parameters / checkpoints
    def param_groups(self, head_lr=1e-3, lora_lr=1e-4, full_lr=1e-5):
        enc = [p for p in self.bb.parameters() if p.requires_grad]
        groups = [{'params': list(self.neck.parameters()) + list(self.head.parameters()), 'lr': head_lr}]
        if enc:
            groups.append({'params': enc, 'lr': full_lr if self.encoder == 'full' else lora_lr})
        return groups

    def trainable_state_dict(self):
        """Everything except the frozen DINOv3 weights (LoRA A/B, neck, decoder); the full model for encoder='full'."""
        return {k: v for k, v in self.state_dict().items()
                if self.encoder == 'full' or not k.startswith('bb.') or '.A' in k or '.B' in k}


def setup_precision(precision):
    if precision in ('tf32', 'bf16'):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
