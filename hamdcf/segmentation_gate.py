"""Diagnostics-only segmentation model: identical to HAMDCFSegmentation except for the DCF gate bias.

Kept out of `hamdcf.segmentation` (which is inside the source-drift guard) so that the formal checkpoints
of the paper-protocol runs remain scoreable. A config selects it with `model.dcf_gate_bias`.
"""
from .gate import DCFGate
from .segmentation import HAMDCFSegmentation


class HAMDCFSegmentationGate(HAMDCFSegmentation):
    def __init__(self, gate_bias=2.0, **options):
        super().__init__(**options)
        self.gate_bias = float(gate_bias)
        for stage in self.decoder:
            stage.up = DCFGate(stage.up.conv.in_channels, stage.up.conv.out_channels, 2, 'up',
                               gate_bias=gate_bias)
