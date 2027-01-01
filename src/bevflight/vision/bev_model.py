"""Learn a local spatial correction conditioned on inverse-projected evidence."""

from torch import nn

from ..model import Land


class BEVHead(nn.Module):
    def __init__(self):
        super().__init__()
        n = len(Land)
        self.stem = nn.Sequential(nn.Conv2d(6 + n, 32, 3, padding=1), nn.SiLU())
        self.context = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2),
            nn.SiLU(),
        )
        self.gate = nn.Sequential(nn.Conv2d(32, 32, 1), nn.Sigmoid())
        self.head = nn.Conv2d(32, n + 2, 1)

    def forward(self, evidence):
        x = self.stem(evidence)
        r = self.head(x + self.gate(x) * self.context(x))
        logits = 4 * evidence[:, 6:] + r[:, 2:]
        ground = evidence[:, 1] * 20 + r[:, 0] * 4
        top = evidence[:, 2] * 40 + r[:, 1] * 8
        return logits, ground, top
