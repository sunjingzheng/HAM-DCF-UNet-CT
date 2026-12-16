# HAM-DCF U-Net for abdominal CT segmentation

[Version 1.2.0](https://github.com/sunjingzheng/HAM-DCF-UNet-CT/releases/tag/v1.2.0) · [All five tables](#manuscript-tables) · [Download data ZIP](https://github.com/sunjingzheng/HAM-DCF-UNet-CT/releases/download/v1.2.0/HAM-DCF-CT-measurements-v1.2.0.zip) · [Results and units](results/README.md) · [Training and replay](REPRODUCE.md) · [Citation](CITATION.cff)

This release covers eight-organ CT segmentation. It includes a slice-wise HAM-DCF U-Net implementation, archived nnU-Net trainer classes and plans, the two-stage native-grid fusion algorithm, and aggregate experiment records.

## How the HAM branches combine

All four members of the corrected 2D ensemble in Table 5 use the same gate design. Each encoder block learns its own scalar parameter α, initialized to zero. [ScalarFusion](hamdcf/blocks.py#L79-L89) computes the attention weight as `g = sigmoid(α)`. The [encoder block](hamdcf/segmentation.py#L31-L37) passes the attention output first and the Mamba output second.

```text
HAM = g × Attention + (1 − g) × Mamba
```

Both branches start with weight 0.5. The learned weight applies to every token, channel and slice in that block. DCF-Up separately recalibrates decoder channels using the input features. The dynamic gate experiments in the [additional measurements](results/README.md) used a different design.

The revised manuscript gives this formula in Eq. (21). The Eq. 20 comment in the archived v1.2.0 implementation refers to earlier numbering.

## How the four slice-wise models work

The [Mamba branch](hamdcf/blocks.py#L57-L76) in Eq. (15) applies a 768-to-768 linear map, a Mamba sequence mixer, and another 768-to-768 linear map. The mixer expands the inner width to 1,536, uses a depthwise convolution of width 4 and has 16 states per inner channel. The [HAM block](hamdcf/segmentation.py#L12-L39) adds its residual after the two branches are combined. The attention path projects the normalized tokens directly to queries, keys and values.

Each [DCF-Up stage](hamdcf/segmentation.py#L47-L78) doubles spatial resolution by bilinear interpolation. Its 3 × 3 convolution changes the channel count before global pooling and skip concatenation. The channel gate operates on the convolution output.

| Stage | Input channels | Output channels | Gate hidden units |
|---|---:|---:|---:|
| 1 | 512 | 256 | 64 |
| 2 | 256 | 128 | 32 |
| 3 | 128 | 64 | 16 |
| 4 | 64 | 16 | 4 |

The corrected 2D ensemble combines a standard model, two exponential-moving-average models with recalibrated batch normalization statistics, and one [decoder gate variant](hamdcf/segmentation_gate.py). Only that variant uses a trainable bias in the second linear layer of each DCF-Up gate, [initialized to 2](hamdcf/gate.py). All four use the same scalar HAM gate.

## Verify the tables

From the repository root, run the following with Python 3.10 or later. This check needs only the standard library.

```bash
python verify.py
```

The script checks file digests, recalculates 19 summary rows from 152 organ-level rows and checks convergence statistics against 1,200 epoch records. It also compares all 132 study cells across the five manuscript tables against the archived aggregates. The 150 literature values are preserved as printed. The [data dictionary](results/README.md) distinguishes development, internal validation and exploratory external measurements.

## Manuscript tables

[Table 1](#table-1) · [Table 2](#table-2) · [Table 3](#table-3) · [Table 4](#table-4) · [Table 5](#table-5) · [Additional results](#additional-results) · [CSV files](results/paper/)

The five tables preserve the row labels, displayed precision and emphasis of the segmentation manuscript (v4, 14 December 2026). We trained on 18 Synapse volumes. Scores from the remaining 12 informed fusion rule selection, so these measurements describe development performance. Fixed rules operate on predicted masks alone at inference. Table 4 uses a separate internal split. [Study measurements](results/summary.csv) and [organ scores](results/organs.csv) retain full precision.

Dice (DSC) is in percent, higher is better. Lower HD95 is better. Our HD95 values use millimetres. GB = gallbladder, KL = left kidney, KR = right kidney, PC = pancreas, SP = spleen, SM = stomach.

### Table 1

Published results and our 2D/3D fusion result on Synapse. [CSV](results/paper/table_1.csv)

| Method | Mean Dice ↑ | HD95 ↓ | Aorta | GB | KL | KR | Liver | PC | SP | SM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net [〔1〕](https://doi.org/10.1007/978-3-319-24574-4_28) | 70.11 | 44.69 | 84.00 | 56.70 | 72.41 | 62.64 | 86.98 | 48.73 | 81.48 | 67.96 |
| R50-ViT+CUP [〔20〕](https://doi.org/10.48550/arXiv.2102.04306) [〔21〕](https://doi.org/10.48550/arXiv.2010.11929) | 71.29 | 32.87 | 73.73 | 55.13 | 75.80 | 72.20 | 91.51 | 45.99 | 81.99 | 73.95 |
| AttnUNet [〔2〕](https://doi.org/10.48550/arXiv.1804.03999) | 71.70 | 34.47 | 82.61 | 61.94 | 76.07 | 70.42 | 87.54 | 46.70 | 80.67 | 67.66 |
| R50 U-Net [〔20〕](https://doi.org/10.48550/arXiv.2102.04306) | 74.68 | 36.87 | 84.18 | 62.84 | 79.19 | 71.29 | 93.35 | 48.23 | 84.41 | 73.92 |
| R50 AttnUNet [〔20〕](https://doi.org/10.48550/arXiv.2102.04306) | 75.57 | 36.97 | 55.92 | 63.91 | 79.20 | 72.71 | 93.56 | 49.37 | 87.19 | 74.95 |
| TransUNet [〔20〕](https://doi.org/10.48550/arXiv.2102.04306) | 77.48 | 31.69 | 87.23 | 63.13 | 81.87 | 77.02 | 94.08 | 55.86 | 85.08 | 75.62 |
| Swin-Unet [〔5〕](https://doi.org/10.1007/978-3-031-25066-8_9) | 77.58 | 27.32 | 81.76 | 65.95 | 82.32 | 79.22 | 93.73 | 53.81 | 88.04 | 75.79 |
| MT-UNet [〔22〕](https://doi.org/10.1109/ICASSP43922.2022.9746172) | 78.59 | 26.59 | 87.92 | 64.99 | 81.47 | 77.29 | 93.06 | 59.46 | 87.75 | 76.81 |
| MedMamba [〔23〕](https://doi.org/10.48550/arXiv.2403.03849) | 79.27 | 28.15 | 86.23 | 67.53 | 81.22 | 78.49 | 94.89 | 58.57 | 89.29 | 78.12 |
| HC-Mamba [〔12〕](https://doi.org/10.48550/arXiv.2405.05007) | 79.58 | 26.34 | 89.93 | 67.65 | 84.57 | 78.27 | 95.38 | 52.08 | 89.49 | 79.84 |
| VM-UNet [〔13〕](https://doi.org/10.48550/arXiv.2402.02491) | 81.08 | 19.21 | 86.40 | 69.41 | 86.16 | 82.76 | 94.17 | 58.80 | 89.51 | 81.40 |
| MISSFormer [〔24〕](https://doi.org/10.1109/TMI.2022.3230943) | 81.96 | 18.20 | 86.99 | 68.65 | 85.21 | 82.00 | 94.41 | 65.67 | 91.92 | 80.81 |
| DCF-Net [〔6〕](https://doi.org/10.1038/s41598-025-19563-w) | 84.44 | 14.02 | 87.97 | 72.67 | 87.04 | 84.51 | 95.25 | 70.37 | 92.35 | 85.22 |
| SCEAF-UNet [〔7〕](https://doi.org/10.1371/journal.pone.0345538) | 84.87 | 14.11 | 89.73 | 72.10 | 88.12 | 83.91 | 95.46 | 71.22 | 92.17 | 86.24 |
| DCANet [〔8〕](https://doi.org/10.3390/s26041300) | 84.80 | 14.73 | 88.77 | 72.81 | 89.08 | 85.50 | 95.15 | 69.85 | 93.36 | 83.92 |
| **HAM-DCF UNet (ours)** | 84.66 | 11.55 | 90.23 | 76.88 | 88.27 | 80.36 | 96.74 | 67.09 | 94.80 | 82.89 |

**Note.** Dice is reported in %. HD95 is in mm for our method and is reproduced as reported for other methods. Evaluation protocols vary. Published means are retained even where they differ from the average of the displayed organ scores (e.g., R50 AttnUNet [〔20〕](https://doi.org/10.48550/arXiv.2102.04306)). The MedMamba segmentation scores are from Table 2 of Xu [〔12〕](https://doi.org/10.48550/arXiv.2405.05007). GB, gallbladder; KL, left kidney; KR, right kidney; PC, pancreas; SP, spleen; SM, stomach.

The first 15 rows are literature comparisons transcribed from the manuscript. The reference numbers link to the works cited there. See the [citation map](results/paper/references.csv) for the separate MedMamba score source. Only the final row comes from our experiments.

### Table 2

Ablation of the HAM encoder and DCF-Up decoder in the 2D/3D fusion pipeline on the Synapse dataset. [CSV](results/paper/table_2.csv)

| Method | DSC ↑ | HD95 ↓ | Aorta | GB | KL | KR | Liver | PC | SP | SM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 81.93 | 15.77 | 88.34 | **76.95** | 86.97 | 77.24 | 96.57 | 58.04 | 92.89 | 78.42 |
| HAM | 82.98 | 14.34 | 88.80 | 76.84 | 88.70 | 76.97 | 96.58 | 61.54 | 94.76 | 79.64 |
| DCF-Up | 83.86 | **11.25** | 89.72 | 76.86 | **88.89** | 77.63 | 96.66 | 66.22 | 93.16 | 81.73 |
| HAM+DCF-Up | **84.66** | 11.55 | **90.23** | 76.88 | 88.27 | **80.36** | **96.74** | **67.09** | **94.80** | **82.89** |

**Note.** DSC (Dice similarity coefficient) and organ-wise Dice values are in %, HD95 is in mm, and the best value in each column is in bold. Abbreviations: GB, gallbladder; KL, left kidney; KR, right kidney; PC, pancreas; SP, spleen; SM, stomach.

### Table 3

Ablation of the attention branch on the Synapse segmentation task. [CSV](results/paper/table_3.csv)

| Method | DSC ↑ | HD95 ↓ | Aorta | GB | KL | KR | Liver | PC | SP | SM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 81.93 | 15.77 | 88.34 | **76.95** | 86.97 | **77.24** | **96.57** | 58.04 | 92.89 | 78.42 |
| Mamba | 82.64 | 14.84 | 88.68 | 76.89 | **87.95** | 74.85 | 96.42 | 63.12 | 95.11 | 78.10 |
| Mamba+DCF-Up | **84.06** | **12.25** | **89.71** | 76.90 | 87.41 | 76.32 | 96.54 | **67.22** | **95.41** | **83.00** |

**Note.** All configurations use the same 12 development volumes and shared 2D/3D inference workflow. DSC and organ-wise Dice values are in %, HD95 is in mm, and the best value in each column is in bold. Abbreviations: GB, gallbladder; KL, left kidney; KR, right kidney; PC, pancreas; SP, spleen; SM, stomach.

Scores on these 12 volumes informed fusion rule selection. The Base row is shared with Table 2.

### Table 4

Training-time and convergence analysis on the internal Synapse split of 14 training and 4 validation cases. [CSV](results/paper/table_4.csv)

| Method | DTB (epoch) ↓ | DTT (epoch) ↓ | ATPE (s) ↓ |
| --- | ---: | ---: | ---: |
| Base | 44 | 44 | **71.75** |
| Base+HAM | 56 | 113 | 85.12 |
| Base+DCF-Up | **19** | 63 | 76.08 |
| Base+HAM+DCF-Up | 43 | 67 | 90.19 |

**Note.** DTB (Dice-to-Baseline) is the first epoch reaching the common 72.774% validation Dice threshold, DTT (Dice-to-Top) is the epoch of each method's own peak validation Dice, and ATPE is the average training time in seconds per epoch. Bold indicates the lowest DTB and ATPE. DTT refers to a different peak for each configuration.

These runs use seed 1234. The [epoch records](results/learning_curves.csv) preserve the unrounded threshold inputs and per-epoch training times.

### Table 5

Fusion inputs and successive projection stages on the 12 Synapse development volumes. [CSV](results/paper/table_5.csv)

| Configuration | Mean Dice ↑ | HD95 ↓ | Aorta | GB | KL | KR | Liver | PC | SP | SM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected 2D ensemble | 82.85 | 21.27 | 90.23 | 69.07 | **88.27** | 80.36 | 95.15 | 67.09 | 89.76 | **82.89** |
| Raw 3D ResEnc-M | **85.03** | 20.53 | **91.86** | 76.87 | 86.35 | **86.50** | 96.03 | **75.13** | 91.96 | 75.57 |
| After GB and liver projection | 84.03 | 12.80 | 90.23 | **76.88** | **88.27** | 80.36 | **96.74** | 67.09 | 89.76 | **82.89** |
| Final fusion after spleen projection | 84.66 | **11.55** | 90.23 | **76.88** | **88.27** | 80.36 | **96.74** | 67.09 | **94.80** | **82.89** |

**Note.** Dice values are in %, HD95 is in mm, and bold indicates all best values at the displayed precision. The first two rows are fusion inputs. The third row already uses 3D information. All rows use the same evaluator. Abbreviations: GB, gallbladder; KL, left kidney; KR, right kidney; PC, pancreas; SP, spleen; SM, stomach.

**Stage interpretation.** The corrected 2D ensemble (82.85% Dice) and standalone 3D model are separate inputs. The first projection transfers the consensus-corrected 3D gallbladder and liver labels to the 2D mask (84.03%). The [second pass](REPRODUCE.md#cpu-fusion) starts again from the original 3D mask and transfers the corrected spleen label to the intermediate mask. The 0.63-point Dice increase and 1.25 mm HD95 reduction compare the final spleen step with this intermediate result. Differences use unrounded measurements.

## Additional results

### A. Single 2D models and fusion stages

These configurations share the same 12 Synapse volumes. The single models and the ensemble are distinct runs. [Full scores](results/summary.csv) · [Organ breakdown](results/organs.csv)

| Configuration | Mean Dice (%) ↑ | Strict HD95 (mm) ↓ |
| --- | ---: | ---: |
| Single 2D Base | 76.31 | 36.28 |
| Single 2D HAM | 77.67 | 35.25 |
| Single 2D DCF-Up | 78.16 | 38.12 |
| Single 2D HAM+DCF-Up | 80.47 | 34.34 |
| Corrected 2D ensemble input | 82.85 | 21.27 |
| After gallbladder and liver projection | 84.03 | 12.80 |
| Standalone 3D ResEnc-M | 85.03 | 20.53 |
| Final fusion after spleen projection | 84.66 | 11.55 |

Relative to standalone 3D, final fusion reduced mean HD95 by 8.98 mm and reduced mean Dice by 0.38 percentage points using unrounded scores.

### B. Internal validation with seed 4321

The HAM arms use a dynamic residual gate. Keep these runs separate from Table 4. [Both sets of runs](results/convergence.csv)

| Arm | DTB (epoch) | DTT (epoch) | ATPE (s) |
| --- | ---: | ---: | ---: |
| base | 37 | 89 | 71.80 |
| ham_dcf | 27 | 52 | 89.54 |
| ham | 39 | 77 | 85.23 |
| dcf | 21 | 76 | 76.22 |

### C. Exploratory external 2D results

TotalSegmentator covers 38 volumes here. The 12-volume abdominal subset is included in the 38. A missed reference-positive organ leaves strict HD95 undefined. These runs evaluate 2D models only. [Measurements](results/summary.csv)

| Arm | Volumes | Present pairs | Misses | Mean Dice (%) ↑ | Strict HD95 (mm) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 38 | 289 | 0 | 77.55 | 34.31 |
| archived_scalar_full | 38 | 289 | 3 | 78.37 | Undefined |
| blind_dynamic_full | 38 | 289 | 0 | 79.89 | 29.63 |
| base | 12 | 92 | 0 | 83.87 | 29.23 |
| archived_scalar_full | 12 | 92 | 0 | 85.93 | 34.06 |
| blind_dynamic_full | 12 | 92 | 0 | 86.89 | 23.16 |

## Reproducibility and access

A CPU replay checked the SHA-256 digests of 36 archived prediction files and reproduced the final arrays byte for byte for all 12 volumes. It also verified the standalone 3D checkpoint digest. The [replay record](results/replay.json) documents a check starting at prediction masks. It used no reference labels and involved no retraining.

The release supports independent aggregate checks, synthetic tests, fusion of aligned masks supplied by the reader and fresh 2D training with authorized data. Regenerating every historical prediction from raw images would additionally require the original splits, checkpoints, exports and preprocessing records. Clinical use has not been evaluated.

Obtain images and annotations under the terms of [Synapse BTCV](https://www.synapse.org/Synapse:syn3193805/wiki/217789) and [TotalSegmentator](https://github.com/wasserth/TotalSegmentator). The release excludes images, annotations, case IDs, case-level scores, prediction masks and model weights. Please keep these files out of issues and pull requests.

## Attribution

Cite the version used. The [TransUNet backbone](hamdcf/vendor/provenance.json) retains its [upstream license](hamdcf/vendor/TransUNet_LICENSE). The volumetric branch uses [nnU-Net](https://github.com/MIC-DKFZ/nnUNet/tree/v2.5.1). Dependencies and datasets retain their own terms. No additional reuse license is granted here for the project files.
