"""Index selected rows in existing packs without expanding them on disk."""
import hashlib
import json
import os
from pathlib import Path

import chess
import numpy as np
import torch
import zstandard as zstd

from neurochess.dataset import DTYPE
from neurochess.encoding import position_key
from scripts.data_shards import COMPACT_MAGIC, decode, _verified_blob

OUT = Path('data/v4-stage3')
OLD = Path('output/data-packages/fresh-v4-merged-v1')
PREP = Path('output/stage3-prep')
MIX = dict(kovax_bt4=.36, lichess_eval=.29, lichess_games=.25,
           chessbench=.06, syzygy_local=.02, lichess_puzzles=.02)


def keys(blob, n):
    # In NCSP1 the final two columns are byte-shuffled position keys and flags.
    with zstd.ZstdDecompressor().stream_reader(blob) as f:
        if f.read(len(COMPACT_MAGIC)) != COMPACT_MAGIC:
            return decode(blob)['key'].copy()
        size = zstd.frame_content_size(blob)
        f.seek(size - 17*n)
        return np.frombuffer(f.read(16*n), 'u1').reshape(16, n).T.copy()


def main():
    final = OUT
    if final.exists():
        raise FileExistsError(final)
    import tempfile
    staging = Path(tempfile.mkdtemp(dir=final.parent, prefix='.stage3-'))
    pools = torch.load('output/run-v4-medium-stage2/last.pt', mmap=True,
                       map_location='cpu', weights_only=False)['mixture']['pools']
    index = json.loads(Path('data/archives/fresh-v4.index.json').read_text())
    sizes = {i['path']: (i['bytes']-384)//DTYPE.itemsize for i in index['files'] if 'bytes' in i}
    seen = set(np.fromfile('data/iron-gate-v4/exclude-keys.bin', 'V16').tolist())
    for fen in Path('data').glob('balanced-openings-*.fen'):
        seen.update(position_key(chess.Board(s)) for s in fen.read_text().splitlines() if s.strip())
    # Exclude full physical shards touched in Stage 2, including prefetched rows.
    entries = json.loads((OLD/'catalog.json').read_text())['shards']
    for src, pool in pools.items():
        used = set(pool['shard_order'][:pool['shard_pos']+1] if pool['epoch']==0 else pool['shard_order'])
        for i, entry in enumerate(e for e in entries if e['source']==src and e['split']=='train'):
            if not used.intersection(range(i*8, i*8+8)):
                continue
            k = keys(_verified_blob(OLD/entry['path'],entry), entry['rows'])
            for j in range(8):
                if 8*i+j in used:
                    seen.update(k[j*16384:(j+1)*16384].view('V16').ravel().tolist())
        print('Exclusions through', src, len(seen), flush=True)
    counts = {}
    for src in MIX:
        folder = staging/src
        folder.mkdir()
        refs = []
        counts[src] = {}
        def add(path, k, idx, label, digest):
            raw = np.ascontiguousarray(k[idx]).view('V16').ravel().tolist()
            def take(x):
                if x in seen:
                    return False
                seen.add(x)
                return True
            keep = np.fromiter(map(take, raw), bool, len(raw))
            idx = idx[keep].astype('<u4')
            if not len(idx):
                return
            name = f'rows-{len(refs):05}.npy'
            np.save(folder/name, idx)
            idx_digest = hashlib.sha256((folder/name).read_bytes()).hexdigest()
            refs.append(dict(path=os.path.relpath(path, folder), rows=len(idx), index=name,
                             sha256=digest, index_sha256=idx_digest, origin=label))
            counts[src][label] = counts[src].get(label, 0) + len(idx)

        roots = [OLD] if src != 'lichess_games' else [Path('data/pack-hq'), Path('data/pack-2021-03'), Path('data/pack-2025-12')]
        p = pools[src]
        prefix = index['datasets']['fresh-v4-new']['sources'][src].get('target',f'fresh-v4-new/{src}')
        unused = set(p['shard_order'][p['shard_pos']+1:]) if p['epoch']==0 else set()
        for root in roots:
            entries = json.loads((root/'catalog.json').read_text())['shards']
            for i,e in enumerate(x for x in entries if x['source']==src and x['split']=='train'):
                path = root/e['path']
                if root == OLD:
                    parts = range(i*8, min(i*8+8,len(p['files'])))
                    if not unused.intersection(parts):
                        continue
                    mask = np.concatenate([np.full(sizes[f"{prefix}/{p['files'][j]}"], j in unused) for j in parts])
                    assert len(mask)==e['rows'], path
                    idx = np.flatnonzero(mask)
                else:
                    if root.name=='pack-2021-03' and i>=4:
                        continue
                    idx = np.arange(e['rows'])
                blob = _verified_blob(path,e)
                k = keys(blob,e['rows'])
                if i==0:
                    assert np.array_equal(k,decode(blob)['key'])
                add(path,k,idx,root.name,e['sha256'])
            if not (folder/'val-000000.npy').exists():
                e = next(x for x in entries if x['source']==src and x['split']=='val')
                a = decode(_verified_blob(root/e['path'],e))
                np.save(folder/'val-000000.npy',a[:2048])
                del a
        print(src,counts[src],flush=True)
        fresh = PREP/('kovax' if src=='kovax_bt4' else src)/src
        if src!='lichess_games':
            if not (fresh/'manifest.json').exists():
                raise RuntimeError(f'Pending {fresh}')
            for path in sorted(fresh.glob('train-*.npy')):
                a = np.load(path,mmap_mode='r')
                assert a.dtype==DTYPE
                add(path,a['key'],np.arange(len(a)),'new',hashlib.sha256(path.read_bytes()).hexdigest())
        (folder/'train-index.json').write_text(json.dumps(refs,indent=2))
        print(src,counts[src],sum(counts[src].values()),flush=True)
    for src, weight in MIX.items():
        if sum(counts[src].values()) < 6000*2048*weight + 64:
            raise ValueError(f'Insufficient rows for {src}')
    manifest = dict(recommended_mixture=MIX,recommended_max_epochs=dict.fromkeys(MIX,1),
                    train_counts=counts)
    (staging/'manifest.json').write_text(json.dumps(manifest,indent=2))
    staging.rename(final)


if __name__=='__main__':
    main()
