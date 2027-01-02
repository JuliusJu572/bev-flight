"""Small joint posterior for a 5 m surface and its conditional water type."""

from torch import nn

from bevflight.vision.fusion_model import FusionHead, torch


class Reader(FusionHead):
    """Reweight the six-way prior and predict names conditionally on water.

    The three conditional probabilities always sum to exactly the mass of
    the broad water class. A type prediction cannot invent additional water.
    """

    def __init__(self, width=32):
        super().__init__(width)
        self.classify[-1] = nn.Conv2d(width, 10, 1)
        self.register_buffer("temperature", torch.ones(2))

    def forward(self, x):
        fine = self.local(x)
        medium = self.mid(fine)
        context = self.far(medium)
        wide = self.up(self.join(medium, context))
        out = self.classify(self.join(fine, wide))
        gate = torch.sigmoid(out[:, 6:7])
        prior = torch.log(x[:, 1:7].clamp(min=0.002))
        return ((1.0 - gate) * prior + gate * out[:, :6]) / self.temperature[0], out[
            :, 7:
        ] / self.temperature[1]
