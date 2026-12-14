"""Explicit manifests and deterministic paired preprocessing; no inferred split."""
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from scipy.ndimage import rotate, zoom
from torch.utils.data import Dataset


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def array(path, key):
    path = Path(path)
    if path.suffixes[-2:] == ['.npy', '.h5']:
        # TransUNet test volumes are h5 files whose dataset is a pickled numpy array.
        with h5py.File(path, 'r') as data:
            value = np.array(data[key][()])
    elif path.suffix == '.npy':
        value = np.load(path, allow_pickle=False)
    elif path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as data:
            value = data[key]
    else:
        with h5py.File(path, 'r') as data:
            value = data[key][...]
    if not np.isfinite(value).all():
        raise ValueError(f'Non-finite data: {path}, key={key}')
    return value


def minmax(x):
    x = np.asarray(x, dtype=np.float32)
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def fit_canvas(array, size=224):
    """Pad or centre-crop to exactly size x size so any slice spacing is accepted."""
    if array.shape[0] == size and array.shape[1] == size:
        return array
    out = np.zeros((size, size), dtype=array.dtype)
    if array.shape[0] > size or array.shape[1] > size:
        top, left = (array.shape[0] - size) // 2, (array.shape[1] - size) // 2
        return array[top:top + size, left:left + size]
    top, left = (size - array.shape[0]) // 2, (size - array.shape[1]) // 2
    out[top:top + array.shape[0], left:left + array.shape[1]] = array
    return out


def read_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest['task'] != 'segmentation':
        raise ValueError('Unknown task')
    root = Path(manifest['root'])
    if not root.is_absolute():
        root = (path.parent / root).resolve()
    manifest['root'] = str(root)
    records = manifest['records']
    case_splits, file_splits = {}, {}
    for record in records:
        if record['split'] not in ('train', 'validation', 'test'):
            raise ValueError('Invalid split')
        case = record['case_id']
        if case in case_splits and case_splits[case] != record['split']:
            raise ValueError(f'Case leakage across splits: {case}')
        case_splits[case] = record['split']
        for role in ('input', 'target'):
            file = (root / record[role]).resolve()
            if file in file_splits and file_splits[file] != record['split']:
                raise ValueError(f'File leakage: {file.name}')
            file_splits[file] = record['split']
            if not file.is_file():
                raise FileNotFoundError(file)
    return manifest


def audit_manifest(manifest):
    """Verify all bytes once and reject exact content duplication across splits."""
    result, seen = {}, {}
    for record in manifest['records']:
        for role in ('input', 'target'):
            name = record[role]
            if name not in result:
                result[name] = file_sha256(Path(manifest['root']) / name)
            key = (result[name], record.get(role + '_key', 'image' if role == 'input' else 'label'))
            if key in seen and seen[key] != record['split']:
                raise ValueError('Identical file and array key appears across splits')
            seen[key] = record['split']
    return result


def load_pair(root, record):
    return tuple(array(Path(root) / record[role], record.get(role + '_key', 'image' if role == 'input' else 'label'))
                 for role in ('input', 'target'))


class TrainingData(Dataset):
    def __init__(self, manifest, seed=1234, image_size=224, organ_only=False):
        self.root = manifest['root']
        self.records = [r for r in manifest['records'] if r['split'] == 'train']
        self.task = manifest['task']
        self.seed, self.epoch, self.image_size = seed, 0, image_size
        if not self.records:
            raise ValueError('No training records')
        if organ_only:
            # The public Synapse training pool contains a large share of slices whose label is entirely
            # background; dropping them raises the fraction of organ-bearing supervision per epoch.
            if self.task != 'segmentation':
                raise ValueError('organ_only sampling is defined for segmentation only')
            kept = []
            for record in self.records:
                _, target = load_pair(self.root, record)
                if np.asarray(target).any():
                    kept.append(record)
            if not kept:
                raise ValueError('organ_only sampling removed every training record')
            self.records = kept

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        x, y = load_pair(self.root, record)
        if x.shape != y.shape:
            raise ValueError('Input/target shape mismatch')
        if x.ndim != 2 or not np.all(y == np.floor(y)) or y.min() < 0 or y.max() > 8:
            raise ValueError('Expected 2D Synapse slice and labels0..8')
        if x.min() < -1e-6 or x.max() > 1 + 1e-6:
            raise ValueError('Synapse requires preprocessed[0,1] images; no silent renormalization')
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        if rng.random() > .5:
            k, axis = int(rng.integers(4)), int(rng.integers(2))
            x, y = np.flip(np.rot90(x, k), axis), np.flip(np.rot90(y, k), axis)
        elif rng.random() > .5:
            angle = int(rng.integers(-20, 20))
            x = rotate(x, angle, order=1, reshape=False, mode='constant', cval=0.)
            y = rotate(y.astype(np.float32), angle, order=0, reshape=False, mode='constant', cval=0.)
        factors = (self.image_size / x.shape[0], self.image_size / x.shape[1])
        x, y = zoom(x, factors, order=3, mode='nearest'), zoom(y.astype(np.float32), factors, order=0, mode='nearest')
        # Zoom is not exact: force the declared canvas and keep labels integral.
        x, y = fit_canvas(x, self.image_size), fit_canvas(np.rint(y), self.image_size)
        return (torch.from_numpy(np.ascontiguousarray(np.clip(x, 0, 1), dtype=np.float32)[None]),
                torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64)))
