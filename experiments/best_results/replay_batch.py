"""Recompute native-grid fusion hashes without opening any reference labels."""
import argparse
import hashlib
import json
from pathlib import Path

from .segmentation import _load_mask, fuse_hybrid


def replay(prior, raw, expected):
    if not expected:
        raise ValueError('Empty reference digest list')
    for directory in (prior, raw):
        if {f.stem for f in directory.glob('*.npz')} != set(expected):
            raise ValueError(f'Unexpected or missing inputs in {directory}')
    actual = {}
    for key in sorted(expected):
        result = fuse_hybrid(_load_mask(prior / (key + '.npz')),
                             _load_mask(raw / (key + '.npz')))
        digest = hashlib.sha256(result.tobytes(order='C')).hexdigest()
        if digest != expected[key]:
            raise ValueError(f'Output array mismatch for {key}')
        actual[key] = digest
    return actual


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior', type=Path)
    parser.add_argument('raw', type=Path)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    expected = json.loads(args.receipt.read_bytes())['array_sha256']
    print('Verified arrays', len(replay(args.prior, args.raw, expected)))
