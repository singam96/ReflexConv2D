import torch
import torch.nn as nn


class ReflexConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size, padding=kernel_size // 2)
        self.squash = nn.Parameter(torch.ones(1, in_channels, 1, 1))
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        out = self.conv(x)
        C, H, W = out.shape[1], out.shape[2], out.shape[3]
        ks = self.conv.weight.shape[2]
        kw = (self.conv.weight * self.squash).sum(dim=1)
        th, tw = (H + ks - 1) // ks, (W + ks - 1) // ks
        kw = kw[:, :, :, None, None].expand(-1, -1, -1, th, tw)
        kw = kw.permute(0, 3, 1, 4, 2).reshape(C, th * ks, tw * ks)
        return self.pointwise(out * kw[:, :H, :W][None]) + self.skip(x)
