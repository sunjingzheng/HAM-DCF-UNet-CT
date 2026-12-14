"""Opt-in variant of the DCF channel gate (Eqs.21-25) used only by the diagnostics runs.

The manuscript gives the gate as GAP -> FC -> ReLU -> FC -> sigmoid and says nothing about the bias of the
second FC. With `bias=False` the gate starts at sigmoid(0) = 0.5 and, under weight decay, converges to a
constant for every sample and channel: we measured per-sample std 1.3e-4..2.9e-4 on the 150-epoch run, so
the whole DCF branch degenerates into a fixed 0.5 rescaling that the following Conv-BN-ReLU then absorbs.

This module keeps `hamdcf.blocks.DCF` byte-identical (it is inside the source-drift guard) and provides the
biased variant outside the guarded set, so the three finished checkpoints stay scoreable.
"""
import torch
from torch import nn

from .blocks import DCF


class DCFGate(DCF):
    """Same computation as DCF, with a bias on the second FC initialised to `gate_bias`."""

    def __init__(self, in_channels, out_channels, spatial_dims, mode, reduction=4, gate_bias=2.0):
        super().__init__(in_channels, out_channels, spatial_dims, mode, reduction)
        hidden = max(out_channels // reduction, 1)
        self.fc = nn.Sequential(nn.Linear(out_channels, hidden, bias=False),
                                nn.ReLU(),
                                nn.Linear(hidden, out_channels, bias=True),
                                nn.Sigmoid())
        with torch.no_grad():
            self.fc[2].bias.fill_(float(gate_bias))
