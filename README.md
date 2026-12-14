# HAM-DCF U-Net for abdominal CT segmentation

[Version 1.0.0](https://github.com/sunjingzheng/HAM-DCF-UNet-CT/releases/tag/v1.0.0) · [Results and units](results/README.md) · [Training and replay](REPRODUCE.md) · [Citation](CITATION.cff)

This release covers eight-organ CT segmentation. It includes a slice-wise HAM-DCF U-Net implementation, archived nnU-Net trainer classes and plans, the two-stage native-grid fusion algorithm, and aggregate experiment records.

## Verify the tables

From the repository root, run the following with Python 3.10 or later. This check needs only the standard library.

```bash
python verify.py
```

The script checks file digests, recalculates 17 summary rows from 136 organ-level rows and checks convergence statistics against 1,200 epoch records. The [data dictionary](results/README.md) distinguishes development, internal validation and exploratory external measurements.

## Synapse development results

The same 12 volumes were evaluated during method development. These comparisons describe that split and cannot establish independent generalization.

| Configuration | Mean Dice (%) ↑ | Strict HD95 (mm) ↓ |
|---|---:|---:|
| Single 2D baseline | 76.31 | 36.28 |
| Single 2D HAM-DCF | 80.47 | 34.34 |
| Corrected 2D ensemble input | 82.85 | 21.27 |
| Standalone 3D ResEnc-M | **85.03** | 20.53 |
| After gallbladder and liver projection | 84.03 | 12.80 |
| Final fusion after spleen projection | 84.66 | **11.55** |

Relative to standalone 3D, final fusion reduced mean HD95 by 8.98 mm and reduced mean Dice by 0.38 percentage points, using unrounded values. The 0.63-point Dice increase measures the last projection alone. The external results cover separate 2D model variants. They do not measure this final fusion pipeline.

## Reproducibility and access

A CPU replay checked the SHA-256 digests of 36 archived prediction files and reproduced the final arrays byte for byte for all 12 volumes. It also verified the standalone 3D checkpoint digest. The [replay record](results/replay.json) documents a check starting at prediction masks. It used no reference labels and involved no retraining.

The release supports independent aggregate checks, synthetic tests, fusion of aligned masks supplied by the reader and fresh 2D training with authorized data. Regenerating every historical prediction from raw images would additionally require the original splits, checkpoints, exports and preprocessing records. Clinical use has not been evaluated.

Obtain images and annotations under the terms of [Synapse BTCV](https://www.synapse.org/Synapse:syn3193805/wiki/217789) and [TotalSegmentator](https://github.com/wasserth/TotalSegmentator). The release excludes images, annotations, case IDs, case-level scores, prediction masks and model weights. Please keep these files out of issues and pull requests.

## Attribution

Cite the version used. The [TransUNet backbone](hamdcf/vendor/provenance.json) retains its [upstream license](hamdcf/vendor/TransUNet_LICENSE). The volumetric branch uses [nnU-Net](https://github.com/MIC-DKFZ/nnUNet/tree/v2.5.1). Dependencies and datasets retain their own terms. No additional reuse license is granted here for the project files.
