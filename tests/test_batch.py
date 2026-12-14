import hashlib
import numpy as np
import pytest

from experiments.best_results.replay_batch import replay


def test_batch(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    zero = np.zeros((4, 4, 4), dtype=np.uint8)
    for directory in (a, b):
        for name in ['one', 'two']:
            np.savez_compressed(directory / (name + '.npz'), prediction=zero)
    expected = dict.fromkeys(['one', 'two'], hashlib.sha256(zero.tobytes()).hexdigest())
    assert replay(a, b, expected) == expected
    with pytest.raises(ValueError, match='mismatch'):
        replay(a, b, dict(expected, two='0' * 64))
    with pytest.raises(ValueError, match='missing'):
        replay(a, b, dict(expected, extra='0' * 64))
