import shutil

import numpy as np
import pytest

pytest.importorskip('zstandard')

from neurochess.dataset import DTYPE
from scripts import data_shards as shards


def _rows(count):
    rows = np.zeros(count, dtype=DTYPE)
    rows['moves'] = -1
    rows['moves'][:, :3] = [23, 18, 7]
    rows['policy'][:, :3] = [1, 0, 0]
    rows['q'][:, :3] = [-0.0, 0.7, -0.1]
    rows['qmask'][:, [0, 2]] = True
    rows['tokens'][:, 2:5] = [2, 12, 0]
    rows['meta'][:, 4] = -1
    rows['value'][:, 1] = 1
    rows['key'][:, 0] = np.arange(count)
    rows['flags'] = 2
    return rows


@pytest.mark.parametrize('fallback', (False, True))
def test_shard_roundtrip_preserves_record_bits(fallback):
    rows = _rows(3)
    rows['moves'][1, 2] = -1
    rows['q'][1, 2] = 0
    rows['qmask'][1, 2] = False
    if fallback:
        rows['q'][1, 2] = -0.0  # Padding with a noncanonical bit pattern.
    blob = shards.encode(rows)
    raw = shards.zstd.ZstdDecompressor().decompress(blob)
    assert raw.startswith(shards.COMPACT_MAGIC) is not fallback
    restored = shards.decode(blob)
    assert restored.dtype == DTYPE
    assert restored.tobytes() == rows.tobytes()
    with pytest.raises(shards.zstd.ZstdError):
        shards.decode(blob[:-1])


@pytest.mark.skipif(shutil.which('rclone') is None, reason='rclone is unavailable')
def test_fetch_only_required_shards_and_reuses_verified_cache(tmp_path):
    dataset = tmp_path / 'input'
    source = dataset / 'lichess_eval'
    source.mkdir(parents=True)
    original = _rows(10)
    for i in range(2):
        np.save(source / f'train-{i:06d}.npy', original[i * 5:(i + 1) * 5])
    np.save(source / 'val-000000.npy', original[:2])
    package = tmp_path / 'package'
    remote = tmp_path / 'remote'
    catalog = shards.pack(dataset, package, 1, 9)
    shards.publish(package, str(remote))
    shards.publish(package, str(remote))  # Same release can be retried.
    span = shards.selection(catalog, ['lichess_eval/train=4:8'])
    assert [(item['row_offset'], item['selected_rows']) for item in span] == [(4, 1), (0, 3)]
    # Simulate downloading into a client with access to only the first required shard.
    (remote / catalog['shards'][1]['path']).unlink()
    selection = ['lichess_eval/train=3']
    cache = tmp_path / 'cache'
    for i in range(2):
        output = tmp_path / f'training-{i}'
        shards.fetch(str(remote), output, selection, cache)
        received = np.load(output / 'lichess_eval/train-000000.npy', allow_pickle=False)
        assert received.tobytes() == original[:3].tobytes()
        assert sorted(p.name for p in (output / 'lichess_eval').glob('*.npy')) == ['train-000000.npy']
        if i == 0:
            (remote / catalog['shards'][0]['path']).unlink()
    # Re-add just the second shard and start within it, with the first shard absent.
    later = remote / catalog['shards'][1]['path']
    shutil.copyfile(package / catalog['shards'][1]['path'], later)
    output = tmp_path / 'later'
    shards.fetch(str(remote), output, ['lichess_eval/train=6:9'], tmp_path / 'cold-cache')
    received = np.load(output / 'lichess_eval/train-000001.npy', allow_pickle=False)
    assert received.tobytes() == original[6:9].tobytes()
