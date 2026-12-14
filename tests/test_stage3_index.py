import hashlib
import json

import numpy as np
import pytest

from neurochess.dataset import DTYPE, EpochSourcePool
from scripts.data_shards import encode
from scripts.prepare_stage3 import keys


def test_indexed_shards_and_resume(tmp_path):
    refs = []
    for i, ext in enumerate(['ncs.zst', 'npy']):
        a = np.zeros(8, dtype=DTYPE)
        a['moves'].fill(-1)
        a['key'][:, 0] = np.arange(i*8, i*8+8)
        path = tmp_path / f'data-{i}.{ext}'
        if ext == 'npy':
            np.save(path, a)
        else:
            path.write_bytes(encode(a))
            np.testing.assert_array_equal(keys(path.read_bytes(), len(a)), a['key'])
        idx = tmp_path / f'rows-{i}.npy'
        np.save(idx, np.array([1, 3, 7], dtype='<u4'))
        refs.append(dict(path=path.name, index=idx.name, rows=3,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         index_sha256=hashlib.sha256(idx.read_bytes()).hexdigest()))
    index = tmp_path / 'train-index.json'
    index.write_text(json.dumps(refs))
    pool = EpochSourcePool(tmp_path, seed=1)
    head = pool.sample(2)
    state = pool.state()
    tail = pool.sample(4)
    assert sorted(np.concatenate([head, tail])['key'][:, 0]) == [1, 3, 7, 9, 11, 15]
    resumed = EpochSourcePool(tmp_path, seed=7)
    resumed.restore(state)
    np.testing.assert_array_equal(resumed.sample(4), tail)
    index.write_text(json.dumps(refs[::-1]))
    with pytest.raises(ValueError, match='index changed'):
        EpochSourcePool(tmp_path, seed=7).restore(state)
    path.write_bytes(b'invalid')
    with pytest.raises(RuntimeError, match='Changed training shard'):
        EpochSourcePool(tmp_path, seed=7).sample(6)
