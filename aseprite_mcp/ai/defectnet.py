"""Small U-Net (NAFNet-style blocks) that marks defects in rough pixel art, per pixel.

    model = DefectNet()
    out = model(rgba)          # rgba (B, 4, H, W) float in [0, 1], any H and W >= 1
    out.shape                  # (B, 15, H, W): channel 0 = changed logit, 1..13 = defect-class logits
                               # (class 0 = none), 14 = line logit

Input features: besides RGBA, 8 channels say whether each 8-neighbour has exactly
the same RGBA. Exact colour identity is what most defects break (specks, near-
duplicate colours, ragged runs) and it is hard to read from float colours, so
the network gets it for free. Pixels outside the image count as transparent.
The model has no global pooling, so each output depends only on a pixel's
neighbourhood; images are zero-padded to a multiple of 8 and cropped back.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_DEFECT = 13
N_OUT = 1 + N_DEFECT + 1
N8 = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
FACTOR = 8  # three 2x downsamplings


def features(x):
    """(B, 4, H, W) RGBA in [0, 1] -> (B, 12, H, W): RGBA + 8 same-as-neighbour flags."""
    h, w = x.shape[-2:]
    p = F.pad(x, (1, 1, 1, 1))
    eq = [(p[..., 1 + dy:1 + dy + h, 1 + dx:1 + dx + w] == x).all(1, keepdim=True).to(x.dtype) for dx, dy in N8]
    return torch.cat([x] + eq, 1)


class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight, self.bias, self.eps = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c)), eps

    def forward(self, x):
        xf = x.float()
        mu = xf.mean(1, keepdim=True)
        y = (xf - mu) * torch.rsqrt(xf.var(1, keepdim=True, unbiased=False) + self.eps)
        return (y * self.weight[None, :, None, None] + self.bias[None, :, None, None]).to(x.dtype)


class Block(nn.Module):
    """NAFNet block: norm, 1x1 expand, 3x3 depthwise, SimpleGate, 1x1; then a gated feed-forward."""

    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = LayerNorm2d(c), LayerNorm2d(c)
        self.a1, self.dw, self.a2 = nn.Conv2d(c, 2 * c, 1), nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c), nn.Conv2d(c, c, 1)
        self.f1, self.f2 = nn.Conv2d(c, 2 * c, 1), nn.Conv2d(c, c, 1)
        self.beta, self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1)), nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        y = self.dw(self.a1(self.n1(x))).chunk(2, 1)
        x = x + self.a2(y[0] * y[1]) * self.beta
        y = self.f1(self.n2(x)).chunk(2, 1)
        return x + self.f2(y[0] * y[1]) * self.gamma


def stack(c, n):
    return nn.Sequential(*[Block(c) for _ in range(n)])


class DefectNet(nn.Module):
    def __init__(self, width=32, enc=(2, 2, 4), mid=6, dec=(2, 2, 2)):
        super().__init__()
        ws = [width * 2 ** i for i in range(len(enc) + 1)]
        self.stem = nn.Conv2d(12, ws[0], 3, padding=1)
        self.enc = nn.ModuleList(stack(c, n) for c, n in zip(ws, enc))
        self.down = nn.ModuleList(nn.Conv2d(a, b, 2, stride=2) for a, b in zip(ws, ws[1:]))
        self.mid = stack(ws[-1], mid)
        self.up = nn.ModuleList(nn.Sequential(nn.Conv2d(b, 2 * b, 1), nn.PixelShuffle(2)) for b in ws[1:])  # b -> b/2
        self.dec = nn.ModuleList(stack(c, n) for c, n in zip(ws, dec))
        self.norm, self.head = LayerNorm2d(ws[0]), nn.Conv2d(ws[0], N_OUT, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(features(x), (0, -w % FACTOR, 0, -h % FACTOR))
        x, skips = self.stem(x), []
        for blocks, down in zip(self.enc, self.down):
            x = blocks(x)
            skips.append(x)
            x = down(x)
        x = self.mid(x)
        for up, blocks, skip in zip(reversed(self.up), reversed(self.dec), reversed(skips)):
            x = blocks(up(x) + skip)
        return self.head(self.norm(x))[..., :h, :w]


def n_params(model):
    return sum(p.numel() for p in model.parameters())
