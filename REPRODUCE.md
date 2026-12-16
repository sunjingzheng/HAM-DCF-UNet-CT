# Running the CT experiments

Run commands from the repository root in a clean Python environment. Use only trusted input files and checkpoints. Keep all case names local.

## CPU fusion

```bash
python -m pip install -r requirements-replay.txt
python -m pytest -q tests experiments/best_results
mkdir -p runs
python -m experiments.best_results.segmentation inputs/prior.npz inputs/raw3d.npz runs/fused.npz
```

Supply a corrected 2D ensemble mask before either projection and a standalone ResEnc-M mask. Each archive contains a single key named prediction with a 3D uint8 array of labels 0 through 8. See the [class order](experiments/best_results/segmentation_training/dataset.json). Confirm that the case, origin, direction, axis order, spacing and grid agree before export. Shape and label checks alone cannot confirm alignment.

[Native-grid fusion](experiments/best_results/segmentation.py#L29-L65) uses the corrected 2D ensemble as the receiving mask. The function arguments are ordered as follows.

```python
from experiments.best_results.segmentation import _component_consensus, _project

first = _component_consensus(raw_3d, prior_2d)
intermediate = _project(prior_2d, first, (2, 5))
second = _component_consensus(raw_3d, intermediate)
final = _project(intermediate, second, (7,))
```

Both passes find 26-connected components of each kidney, liver and spleen in the original 3D mask. If more than half the voxels in a component have the same label in the voting mask, the component takes that label. The voting mask is the corrected 2D ensemble on the first pass and the intermediate mask on the second.

In each projection, only background and target-organ voxels in the receiving mask can change. Each such voxel takes the candidate label if it belongs to a target organ and becomes background otherwise. The first pass targets gallbladder and liver (2 and 5), and the second targets spleen (7).

Replaying these steps on the archived inputs reproduced the final masks voxel for voxel for all 12 development volumes. This check used predictions alone. The public aggregate tables cannot substitute for the private input masks in a replay.

For a private batch, supply two directories of matching NPZ basenames and a JSON object with an array_sha256 field mapping each basename without extension to its expected SHA-256 digest of C-order uint8 output bytes. The batch command fails on missing, extra or mismatched arrays.

```bash
python -m experiments.best_results.replay_batch inputs/prior inputs/raw3d inputs/receipt.json
```

## Fresh single-model experiment

For CPU tests of a small reference model, install requirements-cpu.txt and run `python -m pytest -q model_tests`. For training, use a separate Linux x86-64 environment with CPython 3.10 and the CUDA 11.8 build specified in requirements-cuda.txt. The supplied model uses a sigmoid-transformed scalar gate. A fresh run has its own source fingerprints.

Follow [TransUNet preparation instructions](https://github.com/Beckschen/TransUNet#usage) for the R50+ViT-B/16 backbone and authorized Synapse data. Supply local text files with one ID per line, without extensions. The historical split used 2,211 slices from 18 cases for training and 12 separate volumes for evaluation. Use an empty validation list for that design. Check subject independence and mapping before training.

| Local input | Format |
|---|---|
| splits/train.txt | Slice IDs matching train_npz/&lt;slice&gt;.npz with image and label arrays |
| splits/test.txt | Volume IDs matching test_vol_h5/&lt;case&gt;.npy.h5 with image and label datasets |
| runs/spacing.json | JSON map from case ID to the three physical spacings in millimetres in prepared Z, Y, X order |

Normalize images to [0,1]. Confirm physical spacing and orientation against the original CT for each case. Use fresh output paths and retain the training manifest for evaluation.

```bash
python -m pip install -r requirements-cuda.txt
mkdir -p runs splits
touch splits/empty.txt
python tools/make_manifest.py --task segmentation --root inputs/Synapse \
  --train-list splits/train.txt --validation-list splits/empty.txt \
  --test-list splits/test.txt --output runs/manifest.json
python -m hamdcf.train --config configs/segmentation.json \
  --manifest runs/manifest.json --pretrained inputs/R50+ViT-B_16.npz \
  --output runs/ct2d --stop-after 150 --device cuda
python -m hamdcf.evaluate_official --checkpoint runs/ct2d/last.pth \
  --manifest runs/manifest.json --spacing-by-case runs/spacing.json \
  --output runs/ct2d/eval --device cuda
```

The evaluation writes metrics_test.json and native_masks.npz. A single fresh output cannot reproduce the historical four-member probability ensemble and its native-grid corrections.

## Archived 3D settings

The [trainer classes and plans](experiments/best_results/segmentation_training/) document an nnU-Net v2.5.1 ResEnc-M experiment. The study used a 50-epoch initialization followed by 30 epochs on 18 training cases at an initial learning rate of 0.002. Inference used the final checkpoint, Gaussian weighting, a tile step of 0.5 and no mirroring. Predictions were restored to the native grid. The classes depend on the nnU-Net trainer namespace and run-specific environment variables. Historical orchestration, initialization weights and orientation records are outside this release.

## Automated checks

Run `python verify.py` and `python -m pytest -q tests experiments/best_results model_tests` in the CPU environment. An optional [GitHub Actions workflow](tools/github-actions.example.yml) is provided as a template.
