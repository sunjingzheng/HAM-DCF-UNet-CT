"""Reproduce the fixed two-stage segmentation fusion from prepared masks."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
from scipy.ndimage import label


SOLID_ORGANS = (3, 4, 5, 7)
CONNECTIVITY = np.ones((3, 3, 3), dtype=np.uint8)


def _validate_mask(mask):
    if mask.ndim != 3 or not mask.size or mask.dtype != np.uint8 or mask.max() > 8:
        raise ValueError('Expected a nonempty 3D uint8 mask with class IDs 0 through 8')


def _bounding_slice(mask):
    bounds = []
    for axis in range(3):
        present = np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != axis)))
        bounds.append(slice(max(int(present[0]) - 1, 0), min(int(present[-1]) + 2, mask.shape[axis])))
    return tuple(bounds)


def _component_consensus(prediction, prior):
    output = prediction.copy()
    for organ in SOLID_ORGANS:
        support = prediction == organ
        if not support.any():
            continue
        box = _bounding_slice(support)
        components, number = label(support[box], structure=CONNECTIVITY)
        sizes = np.bincount(components.ravel(), minlength=number + 1)
        votes = np.bincount(components.ravel().astype(np.int64) * 9 + prior[box].ravel(),
                            minlength=(number + 1) * 9).reshape(number + 1, 9)
        remap = np.full(number + 1, organ, dtype=np.uint8)
        majority = votes.max(axis=1) > sizes / 2.
        remap[majority] = votes.argmax(axis=1)[majority]
        region = components > 0
        output[box][region] = remap[components[region]]
    return output


def _project(base, candidate, organs):
    enabled = np.isin(base, (0, *organs))
    output = base.copy()
    selected = np.where(np.isin(candidate, organs), candidate, 0)
    output[enabled] = selected[enabled]
    return output


def fuse_hybrid(prior_2d, raw_3d):
    """Fuse aligned native-grid masks with the frozen gallbladder, liver and spleen policy."""
    _validate_mask(prior_2d)
    _validate_mask(raw_3d)
    if prior_2d.shape != raw_3d.shape:
        raise ValueError('The 2D prior and 3D raw mask must use the same native grid')
    corrected = _component_consensus(raw_3d, prior_2d)
    intermediate = _project(prior_2d, corrected, (2, 5))
    corrected = _component_consensus(raw_3d, intermediate)
    return _project(intermediate, corrected, (7,))


def _load_mask(path):
    with np.load(path, allow_pickle=False) as saved:
        if saved.files != ['prediction']:
            raise ValueError(f'Expected only a prediction array in {path.name}')
        return saved['prediction']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior_2d', type=Path, help='Prepared 2D baseline NPZ')
    parser.add_argument('raw_3d', type=Path, help='Prepared 3D prediction NPZ on the same grid')
    parser.add_argument('output', type=Path, help='New fused NPZ on the same grid')
    args = parser.parse_args()
    try:
        prediction = fuse_hybrid(_load_mask(args.prior_2d), _load_mask(args.raw_3d))
        with TemporaryDirectory(dir=args.output.parent) as folder:
            temporary = Path(folder) / 'prediction.npz'
            np.savez_compressed(temporary, prediction=prediction)
            os.link(temporary, args.output)
    except (OSError, TypeError, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
