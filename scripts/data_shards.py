"""Pack, publish and fetch independently decodable NeuroChess dataset shards."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
from numpy.lib import format as npy_format
import zstandard as zstd

CATALOG = 'catalog.json'
FORMAT = 'neurochess-shards-v1'
COMPACT_MAGIC = b'NCSP1\0\0\0'
SPLITS = ('train', 'val', 'test')
MOVE_FIELDS = ('moves', 'policy', 'q')
SOURCE = re.compile(r'[a-z][a-z0-9_]*')
NPY_NAME = re.compile(r'(train|val|test)-[0-9]{6,}\.npy')
# At most 131,072 rows in a published shard. This also bounds decoder memory.
SHARD_ROWS = 131_072
MAX_FRAME_BYTES = 256 * 1024 * 1024


def _byte_columns(array):
    rows = np.ascontiguousarray(array)
    width = rows.dtype.itemsize * math.prod(rows.shape[1:])
    return rows.view('u1').reshape(len(rows), width).T.tobytes()


def _can_compact(dtype):
    if dtype.names is None or dtype != np.dtype([(name, dtype[name]) for name in dtype.names]):
        return False
    return all(name in dtype.names and dtype[name] == np.dtype((kind, shape)) for name, kind, shape in (
        ('tokens', 'u1', (64,)), ('moves', '<i2', (256,)), ('policy', '<f2', (256,)),
        ('q', '<f2', (256,)), ('qmask', '?', (256,)),
    ))


def encode(rows, level=9):
    """Compress schema-2 rows without changing target floats, masks or move order."""
    if rows.ndim != 1 or not 0 < len(rows) <= SHARD_ROWS or rows.dtype.hasobject or not rows.dtype.itemsize:
        raise ValueError('Expected a nonempty one-dimensional NumPy shard')
    payload = io.BytesIO()
    if _can_compact(rows.dtype):
        moves = rows['moves']
        lengths = np.count_nonzero(moves >= 0, axis=1).astype('<u2')
        active = np.arange(moves.shape[1]) < lengths[:, None]
        mask_bytes = rows['qmask'].view('u1')
        if (np.array_equal(active, moves >= 0) and (moves[~active] == -1).all()
                and not rows['policy'].view('<u2')[~active].any()
                and not rows['q'].view('<u2')[~active].any()
                and not mask_bytes[~active].any() and mask_bytes.max() <= 1
                and rows['tokens'].max() < 16):
            payload.write(COMPACT_MAGIC)
            npy_format.write_array_header_2_0(payload, npy_format.header_data_from_array_1_0(rows))
            payload.write(lengths.tobytes())
            for name in rows.dtype.names:
                column = rows[name]
                if name == 'tokens':
                    column = column[:, ::2] | (column[:, 1::2] << 4)
                elif name in MOVE_FIELDS:
                    column = column.view('<u2')[active]
                elif name == 'qmask':
                    column = np.packbits(column[active])
                payload.write(_byte_columns(column))
    if payload.tell() == 0:
        # Preserve all bytes from older or atypical layouts, including padding and signed zero.
        npy_format.write_array_header_2_0(payload, npy_format.header_data_from_array_1_0(rows))
        payload.write(rows.tobytes())
    if payload.tell() > MAX_FRAME_BYTES:
        raise ValueError('Shard exceeds decoder size limit')
    return zstd.ZstdCompressor(level=level, write_checksum=True).compress(payload.getbuffer())


def decode(compressed):
    size = zstd.frame_content_size(compressed)
    if not 0 < size <= MAX_FRAME_BYTES:
        raise ValueError('Invalid shard frame size')
    raw = zstd.ZstdDecompressor().decompress(compressed, allow_extra_data=False)
    compact = raw.startswith(COMPACT_MAGIC)
    stream = io.BytesIO(raw)
    if compact:
        stream.seek(len(COMPACT_MAGIC))
    if npy_format.read_magic(stream) != (2, 0):
        raise ValueError('Invalid shard header')
    shape, fortran_order, dtype = npy_format.read_array_header_2_0(stream)
    if (len(shape) != 1 or not 0 < shape[0] <= SHARD_ROWS or fortran_order or dtype.hasobject
            or shape[0] * dtype.itemsize > MAX_FRAME_BYTES):
        raise ValueError('Invalid shard schema')
    if not compact:
        if len(raw) - stream.tell() != shape[0] * dtype.itemsize:
            raise ValueError('Invalid NumPy shard length')
        return np.frombuffer(raw, dtype=dtype, offset=stream.tell())
    if not _can_compact(dtype):
        raise ValueError('Invalid compact shard fields')
    rows = np.zeros(shape, dtype=dtype)

    def read_bytes(count):
        data = stream.read(count)
        if len(data) != count:
            raise ValueError('Truncated compact shard')
        return data

    lengths = np.frombuffer(read_bytes(len(rows) * 2), dtype='<u2')
    slots = rows['moves'].shape[1]
    if lengths.max() > slots:
        raise ValueError('Invalid legal move count')
    active = np.arange(slots) < lengths[:, None]
    move_count = int(lengths.sum())
    rows['moves'].fill(-1)
    row_bytes = rows.view('u1').reshape(len(rows), dtype.itemsize)
    for name in dtype.names:
        column = rows[name]
        if name == 'tokens':
            packed = np.frombuffer(read_bytes(32 * len(rows)), dtype='u1').reshape(32, -1).T
            column[:, ::2] = packed & 15
            column[:, 1::2] = packed >> 4
        elif name in MOVE_FIELDS:
            shuffled = np.frombuffer(read_bytes(2 * move_count), dtype='u1').reshape(2, move_count)
            column.view('<u2')[active] = shuffled.T.copy().view('<u2').ravel()
        elif name == 'qmask':
            packed = np.frombuffer(read_bytes((move_count + 7) // 8), dtype='u1')
            column[active] = np.unpackbits(packed, count=move_count)
        else:
            width = dtype[name].itemsize
            offset = dtype.fields[name][1]
            shuffled = np.frombuffer(read_bytes(width * len(rows)), dtype='u1').reshape(width, -1)
            row_bytes[:, offset:offset + width] = shuffled.T
    if stream.read(1):
        raise ValueError('Trailing bytes in compact shard')
    return rows


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def _check_new(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)


def _input_parts(root, split):
    return sorted(p for p in root.glob(f'{split}-*.npy') if NPY_NAME.fullmatch(p.name))


def pack(dataset, output, parts, level):
    _check_new(output)
    if not dataset.is_dir():
        raise NotADirectoryError(dataset)
    entries = []
    provenance = {}
    dtype = None
    with TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as staging:
        staging = Path(staging)
        for source in sorted(p for p in dataset.iterdir() if p.is_dir() and SOURCE.fullmatch(p.name)):
            for split in SPLITS:
                files = _input_parts(source, split)
                for start in range(0, len(files), parts):
                    index = start // parts
                    arrays = [np.load(path, mmap_mode='r', allow_pickle=False) for path in files[start:start + parts]]
                    if dtype is None:
                        dtype = arrays[0].dtype
                    if any(array.dtype != dtype or array.ndim != 1 for array in arrays):
                        raise ValueError(f'Inconsistent training schema in {source}/{split}')
                    # Copy exact in-memory bytes rather than casting structured arrays.
                    rows = np.empty(sum(map(len, arrays)), dtype=dtype)
                    offset = 0
                    for array in arrays:
                        rows[offset:offset + len(array)].view('u1')[:] = array.view('u1')
                        offset += len(array)
                    blob = encode(rows, level)
                    path = f'{source.name}/{split}-{index:06d}.ncs.zst'
                    target = staging / path
                    target.parent.mkdir(exist_ok=True)
                    target.write_bytes(blob)
                    entries.append(dict(path=path, source=source.name, split=split, rows=len(rows),
                                        bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest()))
            if (source / 'manifest.json').is_file() and (staging / source.name).exists():
                provenance[source.name] = _read_json(source / 'manifest.json').get('provenance', {})
        if not entries:
            raise ValueError(f'No dataset shards in {dataset}')
        manifest = _read_json(dataset / 'manifest.json') if (dataset / 'manifest.json').exists() else {}
        catalog = dict(format=FORMAT, dataset_manifest=manifest, source_provenance=provenance, shards=entries)
        _write_json(staging / CATALOG, catalog)
        staging.rename(output)
    return catalog


def read_catalog(path):
    catalog = _read_json(path)
    if catalog['format'] != FORMAT or not catalog['shards']:
        raise ValueError('Unsupported or empty shard catalog')
    seen = set()
    for entry in catalog['shards']:
        path, source, split = (entry[field] for field in ('path', 'source', 'split'))
        if (path in seen or not SOURCE.fullmatch(source) or split not in SPLITS
                or not re.fullmatch(rf'{source}/{split}-[0-9]{{6,}}\.ncs\.zst', path)
                or type(entry['rows']) is not int or not 0 < entry['rows'] <= SHARD_ROWS
                or type(entry['bytes']) is not int or entry['bytes'] <= 0
                or not re.fullmatch(r'[0-9a-f]{64}', entry['sha256'])):
            raise ValueError(f'Invalid catalog entry {entry}')
        seen.add(path)
    return catalog


def selection(catalog, takes):
    selected = []
    seen = set()
    for take in takes:
        key, count = take.split('=', 1)
        source, split = key.split('/', 1)
        if key in seen:
            raise ValueError(f'Repeated selection {key}')
        seen.add(key)
        entries = [item for item in catalog['shards'] if item['source'] == source and item['split'] == split]
        total = sum(item['rows'] for item in entries)
        if ':' in count:
            start, stop = map(int, count.split(':', 1))
        else:
            start, stop = 0, total if count == 'all' else int(count)
        if not 0 <= start < stop <= total:
            raise ValueError(f'{key} has {total:,} rows, requested {count}')
        cursor = 0
        for item in entries:
            end = cursor + item['rows']
            if end > start:
                first = max(start, cursor)
                selected.append({**item, 'row_offset': first - cursor, 'selected_rows': min(end, stop) - first})
            if end >= stop:
                break
            cursor = end
    return selected


def _rclone(*args):
    subprocess.run(['rclone', *map(str, args)], check=True)


def _remote(root, path):
    return f'{root.rstrip("/")}{"" if root.endswith(":") else "/"}{path}'


def _verified_blob(path, entry):
    if path.stat().st_size != entry['bytes']:
        raise ValueError(f'Shard size mismatch: {path}')
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != entry['sha256']:
        raise ValueError(f'Shard checksum mismatch: {path}')
    return blob


def publish(package, destination):
    catalog = read_catalog(package / CATALOG)
    with NamedTemporaryFile(mode='w', encoding='utf-8') as include:
        for item in catalog['shards']:
            _verified_blob(package / item['path'], item)
            include.write(item['path'] + '\n')
        include.flush()
        _rclone('copy', '--immutable', '--checksum', '--stats', '15s', '--stats-one-line',
                '--stats-log-level', 'NOTICE', '--files-from-raw', include.name, package, destination)
    _rclone('copyto', '--immutable', '--checksum', package / CATALOG, _remote(destination, CATALOG))


def fetch(origin, output, takes, cache):
    _check_new(output)
    with TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as staging:
        staging = Path(staging)
        catalog_file = staging / CATALOG
        _rclone('copyto', _remote(origin, CATALOG), catalog_file)
        catalog = read_catalog(catalog_file)
        selected = selection(catalog, takes)
        counts = Counter()
        cache.mkdir(parents=True, exist_ok=True)
        for item in selected:
            cached = cache / f'{item["sha256"]}.ncs.zst'
            try:
                blob = _verified_blob(cached, item)
            except (FileNotFoundError, ValueError):
                with TemporaryDirectory(dir=cache) as temporary:
                    downloaded = Path(temporary) / cached.name
                    _rclone('copyto', _remote(origin, item['path']), downloaded)
                    blob = _verified_blob(downloaded, item)
                    downloaded.replace(cached)
            rows = decode(blob)
            if len(rows) != item['rows']:
                raise ValueError(f'Row count mismatch: {item["path"]}')
            target = staging / item['path'].removesuffix('.ncs.zst')
            target.parent.mkdir(exist_ok=True)
            start, take_rows = item['row_offset'], item['selected_rows']
            np.save(target.with_suffix('.npy'), rows[start:start + take_rows], allow_pickle=False)
            counts[item['source'], item['split']] += take_rows
        provenance = catalog.get('source_provenance', {})
        for source in {item['source'] for item in selected}:
            _write_json(staging / source / 'manifest.json', dict(
                schema=2, counts={split: counts[source, split] for split in SPLITS},
                provenance=provenance.get(source, {}),
            ))
        manifest = catalog.get('dataset_manifest', {}).copy()
        manifest['train_rows'] = {source: n for (source, split), n in counts.items() if split == 'train'}
        manifest['shard_selection'] = selected
        _write_json(staging / 'manifest.json', manifest)
        catalog_file.unlink()
        staging.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    pack_args = commands.add_parser('pack')
    pack_args.add_argument('dataset', type=Path)
    pack_args.add_argument('output', type=Path)
    pack_args.add_argument('--parts', type=int, choices=range(1, 9), default=8)
    pack_args.add_argument('--level', type=int, choices=range(1, 20), default=9)
    publish_args = commands.add_parser('publish')
    publish_args.add_argument('package', type=Path)
    publish_args.add_argument('destination')
    for command in ('plan', 'fetch'):
        sub = commands.add_parser(command)
        sub.add_argument('origin')
        sub.add_argument('--take', action='append', required=True, metavar='SOURCE/SPLIT=ROWS|START:STOP|all')
        if command == 'fetch':
            sub.add_argument('output', type=Path)
            sub.add_argument('--cache', type=Path, default=Path.home() / '.cache' / 'neurochess-shards')
    unpack = commands.add_parser('unpack')
    unpack.add_argument('shard', type=Path)
    unpack.add_argument('output', type=Path, help='Output .npy file')
    args = parser.parse_args()
    if args.command == 'pack':
        catalog = pack(args.dataset, args.output, args.parts, args.level)
        print(f'Packed {len(catalog["shards"]):,} shards')
    elif args.command == 'publish':
        publish(args.package, args.destination)
    elif args.command == 'plan':
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / CATALOG
            _rclone('copyto', _remote(args.origin, CATALOG), path)
            selected = selection(read_catalog(path), args.take)
        print(json.dumps(dict(rows=sum(s['selected_rows'] for s in selected),
                              bytes=sum(s['bytes'] for s in selected), shards=selected), indent=2))
    elif args.command == 'fetch':
        fetch(args.origin, args.output, args.take, args.cache)
    else:
        if args.output.suffix != '.npy':
            parser.error('unpack output must end in .npy')
        rows = decode(args.shard.read_bytes())
        _check_new(args.output)
        with NamedTemporaryFile(dir=args.output.parent) as temporary:
            np.save(temporary, rows, allow_pickle=False)
            temporary.flush()
            # Link only if the destination still does not exist.
            args.output.hardlink_to(temporary.name)


if __name__ == '__main__':
    main()
