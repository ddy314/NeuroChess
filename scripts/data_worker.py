"""Run one resumable download, labeling, packaging, and publication job."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.data_shards import pack, publish


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog='Pass collector options after --.')
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--destination', required=True, help='rclone release directory')
    parser.add_argument('--raw-cache', type=Path, help='Persistent raw prefix cache, shared between jobs if desired')
    parser.add_argument('--download-ahead-mib', type=int, default=512)
    parser.add_argument('collector', nargs=argparse.REMAINDER, help='Options for scripts.prepare_local_data')
    args = parser.parse_args()
    options = args.collector
    if not options or options[0] != '--':
        parser.error('Place -- followed by --sources and collector options at the end')
    options = options[1:]
    flags = {arg.split('=', 1)[0] for arg in options if arg.startswith('--')}
    if '--sources' not in flags or flags & {'--out', '--stockfish', '--no-stockfish', '--keep-raw'}:
        parser.error('Specify --sources. The worker manages output, Stockfish and raw caching.')
    if args.download_ahead_mib < 1:
        parser.error('--download-ahead-mib must be positive')

    stockfish = '/usr/local/bin/stockfish'
    if not os.access(stockfish, os.X_OK):
        raise RuntimeError(f'Stockfish not executable: {stockfish}')
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    dataset, package = work / 'rows', work / 'package'
    recipe = dict(collector=options, destination=args.destination)
    with (work / '.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recipe_path = work / 'recipe.json'
        if recipe_path.exists():
            if json.loads(recipe_path.read_text()) != recipe:
                raise ValueError('Job recipe changed. Use a new --work-dir for a different job.')
        else:
            if dataset.exists() or package.exists():
                raise FileExistsError(f'Existing output without a worker recipe: {work}')
            temporary = recipe_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(recipe, indent=2) + '\n')
            temporary.replace(recipe_path)

        if not package.exists():
            env = {
                **os.environ,
                'NEUROCHESS_RAW_CACHE': str(args.raw_cache or work / 'raw'),
                'NEUROCHESS_DOWNLOAD_AHEAD_MIB': str(args.download_ahead_mib),
            }
            subprocess.run([
                sys.executable, '-m', 'scripts.prepare_local_data', *options,
                '--out', str(dataset), '--stockfish', stockfish, '--require-quota',
            ], env=env, check=True)
            print('  [worker] Packing labeled rows', flush=True)
            pack(dataset, package, 8, 9)
        print(f'  [worker] Publishing to {args.destination}', flush=True)
        publish(package, args.destination)


if __name__ == '__main__':
    main()
