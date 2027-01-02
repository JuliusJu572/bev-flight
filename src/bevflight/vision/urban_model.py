"""Two small networks for the Zürich experiment. No pretrained parameters."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU()
    )


class Gate(nn.Module):
    """Spatial context mixed through a learned per-location channel gate."""

    def __init__(self, n, dilation=1):
        super().__init__()
        self.context = nn.Sequential(
            nn.Conv2d(n, n, 3, 1, dilation, dilation, groups=n, bias=False),
            nn.BatchNorm2d(n),
            nn.SiLU(),
            nn.Conv2d(n, 2 * n, 1),
        )
        self.project = nn.Conv2d(n, n, 1)

    def forward(self, x):
        v, k = self.context(x).chunk(2, dim=1)
        return x + self.project(v * torch.sigmoid(k))


class ViewNet(nn.Module):
    """RGB, sparse axial range interpolants and camera rays → depth and semantic logits."""

    def __init__(self):
        super().__init__()
        self.local = conv(9, 16)
        self.mid = nn.Sequential(conv(16, 24, 2), Gate(24))
        self.deep = nn.Sequential(conv(24, 40, 2), Gate(40), Gate(40, 2), Gate(40))
        self.merge = nn.Sequential(conv(64, 24), Gate(24))
        self.head = nn.Sequential(conv(40, 24), Gate(24), nn.Conv2d(24, 8, 1))

    @staticmethod
    def up(x):
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x):
        lo = self.local(x)
        mid = self.mid(lo)
        m = self.merge(torch.cat([mid, self.up(self.deep(mid))], 1))
        y = self.head(torch.cat([lo, self.up(m)], 1))
        depth = (x[:, 3:4] + y[:, 7:8] * 0.25).clamp(0.0025, 2.5) * 100
        return y[:, :7], depth


class BasicColumns(nn.Module):
    """One grid update. Temporal evidence is kept separately in persistent world cells."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            conv(14, 24),
            Gate(24),
            conv(24, 32),
            Gate(32, 2),
            Gate(32, 4),
            Gate(32),
            conv(32, 24),
            nn.Conv2d(24, 8, 1),
        )

    def forward(self, x):
        y = self.layers(x)
        # Bound the learned correction. The safety interval uses the raw return.
        top = x[:, 1:2] * 100 + 0.75 * torch.tanh(y[:, 6:7])
        ground = torch.minimum(top, x[:, 2:3] * 100 + 10 * y[:, 7:8])
        return y[:, :6], top, ground


class ColumnNet(nn.Module):
    """Fuse local surface shape and projected texture at two spatial scales."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(conv(22, 32), Gate(32), conv(32, 32))
        self.context = nn.Sequential(conv(32, 40, 2), Gate(40), Gate(40, 2), Gate(40))
        self.mix = nn.Sequential(conv(72, 32), Gate(32), Gate(32), nn.Conv2d(32, 8, 1))

    def forward(self, x):
        lo = self.local(x)
        deep = F.interpolate(
            self.context(lo), scale_factor=2, mode="bilinear", align_corners=False
        )
        y = self.mix(torch.cat([lo, deep], 1))
        top = x[:, 1:2] * 100 + 0.75 * torch.tanh(y[:, 6:7])
        ground = torch.minimum(top, x[:, 2:3] * 100 + 10 * y[:, 7:8])
        return y[:, :6], top, ground


class ScanView(nn.Module):
    """Combine ViT semantics with rays cast through noisy, visible range returns."""

    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(conv(23, 32), Gate(32))
        self.context = nn.Sequential(conv(32, 48, 2), Gate(48), conv(48, 48), Gate(48, 2))
        self.head = nn.Sequential(conv(80, 32), Gate(32), nn.Conv2d(32, 9, 1))

    def forward(self, x):
        lo = self.detail(x)
        hi = F.interpolate(self.context(lo), scale_factor=2, mode="bilinear", align_corners=False)
        a = self.head(torch.cat([lo, hi], dim=1))
        p = x[:, :7]
        logits = a[:, :7] + 0.65 * torch.log(p.clamp(min=0.001))
        gate = torch.sigmoid(2.0 + a[:, 7:8]) * x[:, 12:13]
        d = gate * x[:, 11:12] + (1 - gate) * x[:, 7:8]
        return logits, (d + 0.005 * a[:, 8:9]).clamp(0.0025, 2.5) * 100


class ScanColumns(nn.Module):
    """Fuse image votes, measured geometry and local appearance at three scales."""

    def __init__(self):
        super().__init__()
        self.fine = nn.Sequential(conv(43, 40), Gate(40), conv(40, 40))
        self.mid = nn.Sequential(conv(40, 56, 2), Gate(56), conv(56, 56))
        self.deep = nn.Sequential(conv(56, 72, 2), Gate(72), Gate(72, 2), Gate(72))
        self.up = nn.Sequential(conv(128, 48), Gate(48))
        self.head = nn.Sequential(conv(88, 40), Gate(40), conv(40, 32), nn.Conv2d(32, 8, 1))

    def forward(self, x):
        fine = self.fine(x)
        mid = self.mid(fine)
        deep = ViewNet.up(self.deep(mid))
        coarse = ViewNet.up(self.up(torch.cat([mid, deep], 1)))
        y = self.head(torch.cat([fine, coarse], 1))
        # Smooth only the estimated mean. Flight checks have a separate ceiling.
        top = x[:, 1:2] * 100 + 0.75 * torch.tanh(y[:, 6:7] + x[:, 40:41] * 0.7)
        ground = torch.minimum(top, x[:, 2:3] * 100 + 10 * y[:, 7:8])
        return y[:, :6], top, ground


class TemporalColumns(nn.Module):
    """A gated residual over a strong, interpretable probability baseline."""

    def __init__(self):
        super().__init__()
        from .temporal_columns import CHANNELS

        self.detail = nn.Sequential(conv(CHANNELS, 36), Gate(36))
        self.context = nn.Sequential(conv(36, 48, 2), Gate(48), Gate(48, 2), Gate(48, 3))
        self.mix = nn.Sequential(conv(84, 36), Gate(36), nn.Conv2d(36, 7, 1))
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, x):
        fine = self.detail(x)
        spatial = ViewNet.up(self.context(fine))
        residual = self.mix(torch.cat((fine, spatial), 1))
        logp = torch.log(x[:, 1:7].clamp(min=1.0e-4))
        gate = torch.sigmoid(residual[:, 6:7])
        return (logp + gate * residual[:, :6],)
