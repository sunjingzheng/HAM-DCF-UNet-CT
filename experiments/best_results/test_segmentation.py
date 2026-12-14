from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from segmentation import _component_consensus, fuse_hybrid


def test_component_consensus_joins_diagonal_voxels_and_preserves_ties():
    raw = np.zeros((8, 8, 8), dtype=np.uint8)
    prior = np.zeros_like(raw)
    diagonal = (np.arange(3),) * 3
    raw[diagonal] = 5
    prior[0, 0, 0] = prior[1, 1, 1] = 5
    raw[5, 5, 5:7] = 7
    prior[5, 5, 5] = 5

    result = _component_consensus(raw, prior)

    np.testing.assert_array_equal(result[diagonal], [5, 5, 5])
    np.testing.assert_array_equal(result[5, 5, 5:7], [7, 7])


def test_two_stages_update_consensus_and_protect_other_organs():
    raw = np.zeros((8, 8, 8), dtype=np.uint8)
    prior = np.zeros_like(raw)
    raw[0, 0, :5] = 7
    prior[0, 0, :5] = [0, 0, 2, 5, 7]
    raw[2, 2, :2] = 2
    raw[4, 4, :3] = 5
    prior[4, 4, :2] = 5
    raw[7, 7, :3] = 7
    prior[7, 7, :2] = 7
    preserved = (1, 3, 4, 6, 8)
    prior[2, 2, 1] = 1
    prior[2, 4, :4] = preserved[1:]
    reference = prior.copy()

    result = fuse_hybrid(prior, raw)

    np.testing.assert_array_equal(result[0, 0, :5], np.zeros(5))
    np.testing.assert_array_equal(result[2, 2, :2], [2, 1])
    np.testing.assert_array_equal(result[4, 4, :3], [5, 5, 5])
    np.testing.assert_array_equal(result[7, 7, :3], [7, 7, 7])
    for organ in preserved:
        np.testing.assert_array_equal(result == organ, prior == organ)
    np.testing.assert_array_equal(prior, reference)


def test_rejects_mismatched_grids_and_cli_writes_a_prediction(tmp_path):
    prior = np.zeros((2, 3, 4), dtype=np.uint8)
    raw = prior.copy()
    raw[0, 1, 2] = 2
    with pytest.raises(ValueError, match='same native grid'):
        fuse_hybrid(prior, raw.transpose(1, 0, 2))

    first, second, result = (tmp_path / f'{name}.npz' for name in ('prior', 'raw', 'result'))
    np.savez_compressed(first, prediction=prior)
    np.savez_compressed(second, prediction=raw)
    command = [sys.executable, str(Path(__file__).with_name('segmentation.py')), str(first), str(second), str(result)]
    subprocess.run(command, check=True)
    with np.load(result, allow_pickle=False) as saved:
        assert saved.files == ['prediction']
        np.testing.assert_array_equal(saved['prediction'], fuse_hybrid(prior, raw))
    before = result.read_bytes()
    duplicate = subprocess.run(command, capture_output=True)
    assert duplicate.returncode == 2 and result.read_bytes() == before
