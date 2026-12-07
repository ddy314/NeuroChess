#!/usr/bin/env python3
"""Pull completed .npy shards from a Colab CLI session via rsync over colab ssh.

Supports both one-shot sync and continuous streaming pull (`--stream`) over a
single persistent SSH ControlMaster tunnel with automatic reconnect.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KEY = Path.home() / '.ssh/id_ed25519_colab'
COLAB_BIN = shutil.which('colab') or str(Path.home() / '.local/bin/colab')


def count_local_shards(dest: Path) -> tuple[int, dict[str, dict[str, int]]]:
    counts: dict[str, dict[str, int]] = {}
    total = 0
    if not dest.exists():
        return 0, counts
    for src_dir in sorted(dest.iterdir()):
        if not src_dir.is_dir() or src_dir.name.startswith(('_', '.')):
            continue
        c = {'train': 0, 'val': 0, 'test': 0}
        for s in ('train', 'val', 'test'):
            for p in src_dir.glob(f'{s}-*.npy'):
                try:
                    c[s] += len(np.load(p, mmap_mode='r', allow_pickle=False))
                except (ValueError, OSError, EOFError):
                    pass
        counts[src_dir.name] = c
        total += sum(c.values())
    return total, counts


def _ssh_base_opts(identity: Path, pub: Path, session: str, force: bool = False) -> list[str]:
    force_flag = '--force ' if force else ''
    proxy = f'{COLAB_BIN} ssh --proxy-mode {force_flag}-s {session} -i {pub}'
    return [
        '-i', str(identity),
        '-o', 'StrictHostKeyChecking=no',
        '-o', 'UserKnownHostsFile=/dev/null',
        '-o', 'LogLevel=ERROR',
        '-o', 'ServerAliveInterval=15',
        '-o', 'ServerAliveCountMax=3',
        '-o', f'ProxyCommand={proxy}',
    ]


def _ensure_control_master(sock: Path, identity: Path, pub: Path, session: str, force: bool = False) -> bool:
    if sock.exists():
        chk = subprocess.run(
            ['ssh', '-S', str(sock), '-O', 'check', 'root@colab'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if chk.returncode == 0:
            return True
        sock.unlink(missing_ok=True)
    for use_force in ([True] if force else [False, True]):
        sock.unlink(missing_ok=True)
        cmd = [
            'timeout', '30',
            'ssh', '-fNM', '-S', str(sock),
            *_ssh_base_opts(identity, pub, session, force=use_force),
            'root@colab',
        ]
        # Never pass pipes (capture_output=True) to `ssh -f`: the backgrounded
        # ControlMaster inherits the pipe FDs and blocks communicate() until exit.
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0 and sock.exists():
            return True
    return False


def _close_control_master(sock: Path) -> None:
    if sock.exists():
        subprocess.run(
            ['ssh', '-S', str(sock), '-O', 'exit', 'root@colab'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        sock.unlink(missing_ok=True)


def _rsync_via_socket(sock: Path, remote_dir: str, local_dir: Path, timeout_sec: int, quiet: bool = False) -> int:
    ssh_cmd = f'ssh -S {sock} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR'
    cmd = [
        'rsync',
        '-a' if quiet else '-av',
        '--partial-dir=.rsync-partial',
        '--timeout=120',
        '--exclude=*.tmp.npy',
        '--exclude=_downloads/',
        '--exclude=_tmp_bags/',
        '-e', ssh_cmd,
        f'root@colab:{remote_dir.rstrip("/")}/',
        str(local_dir) + '/',
    ]
    if quiet:
        cmd.append('--out-format=%n')
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL)
    return res.returncode


def _remote_snapshot(sock: Path, remote_dir: str) -> tuple[bool, str, bool, bool]:
    """Return (ok, file_sig, job_alive, all_done) over the warm ControlMaster socket."""
    script = (
        f"find {remote_dir} -maxdepth 2 -type f \\( -name '*.npy' -o -name '*.json' \\) "
        f"! -name '*.tmp.npy' -printf '%P:%s\\n' 2>/dev/null | sort; "
        f"echo '__STATE__'; "
        f"pgrep -f prepare_local_data >/dev/null && echo 'ALIVE=1' || echo 'ALIVE=0'; "
        f"grep -q 'All done!' /content/prepare.log 2>/dev/null && echo 'DONE=1' || echo 'DONE=0'"
    )
    res = subprocess.run(
        ['timeout', '15', 'ssh', '-S', str(sock), 'root@colab', script],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or '__STATE__' not in res.stdout:
        return False, '', True, False
    files_part, state_part = res.stdout.split('__STATE__', 1)
    alive = 'ALIVE=1' in state_part
    done = 'DONE=1' in state_part
    return True, files_part.strip(), alive, done


def _print_counts(local_dir: Path) -> None:
    total, counts = count_local_shards(local_dir)
    ts = time.strftime('%H:%M:%S')
    summary = ', '.join(f'{k}={sum(v.values()):,}' for k, v in counts.items())
    print(f'[{ts}] Local synced total: {total:,} ({summary})', flush=True)


def pull_once(
    session: str,
    remote_dir: str,
    local_dir: Path,
    identity: Path,
    timeout_sec: int,
    show_log: bool,
) -> int:
    local_dir.mkdir(parents=True, exist_ok=True)
    lock_path = local_dir / '.sync.lock'
    with lock_path.open('w') as lf:
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Another sync_colab_data instance is already running; skipping.', flush=True)
            return 0

        pub = Path(str(identity) + '.pub')
        if not pub.exists():
            raise FileNotFoundError(f'Missing SSH public key {pub}')

        sock = Path(f'/tmp/colab-sync-{session}-{os.getpid()}.sock')
        try:
            if not _ensure_control_master(sock, identity, pub, session):
                print('Failed to open SSH ControlMaster to Colab.', file=sys.stderr, flush=True)
                return 1
            rc = _rsync_via_socket(sock, remote_dir, local_dir, timeout_sec, quiet=False)
            if rc not in (0, 23, 24, 124):
                print(f'rsync exited with code {rc}', file=sys.stderr, flush=True)
            _print_counts(local_dir)

            if show_log:
                tail = subprocess.run(
                    ['timeout', '15', 'ssh', '-S', str(sock), 'root@colab', 'tail -n 12 /content/prepare.log 2>/dev/null || true'],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                )
                if tail.stdout.strip():
                    print('--- Remote /content/prepare.log tail ---', flush=True)
                    print(tail.stdout.strip(), flush=True)
            return 0 if rc in (0, 23, 24) else rc
        finally:
            _close_control_master(sock)


def stream_loop(
    session: str,
    remote_dir: str,
    local_dir: Path,
    identity: Path,
    timeout_sec: int,
    poll_seconds: float,
) -> int:
    local_dir.mkdir(parents=True, exist_ok=True)
    lock_path = local_dir / '.sync.lock'
    with lock_path.open('w') as lf:
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Another sync_colab_data instance is already running; exiting.', flush=True)
            return 1

        pub = Path(str(identity) + '.pub')
        if not pub.exists():
            raise FileNotFoundError(f'Missing SSH public key {pub}')

        sock = Path(f'/tmp/colab-sync-{session}-{os.getpid()}.sock')
        stop = False

        def _handle_sig(_signum, _frame):
            nonlocal stop
            stop = True

        signal.signal(signal.SIGTERM, _handle_sig)
        signal.signal(signal.SIGINT, _handle_sig)

        last_sig: str | None = None
        consec_failures = 0
        print(f'[{time.strftime("%H:%M:%S")}] Starting persistent SSH stream sync from {session}:{remote_dir} -> {local_dir}', flush=True)
        try:
            while not stop:
                try:
                    if not _ensure_control_master(sock, identity, pub, session):
                        consec_failures += 1
                        st = subprocess.run(['timeout', '15', COLAB_BIN, 'status', '-s', session], capture_output=True, text=True)
                        if 'not found' in (st.stdout + st.stderr).lower() and consec_failures >= 3:
                            print(f'[{time.strftime("%H:%M:%S")}] Colab session {session} no longer exists. Stopping stream sync.', flush=True)
                            return 0
                        wait = min(60.0, 5.0 * consec_failures)
                        print(f'[{time.strftime("%H:%M:%S")}] SSH tunnel connect failed (attempt {consec_failures}); retrying in {wait:.0f}s...', flush=True)
                        time.sleep(wait)
                        continue

                    ok, sig, alive, done = _remote_snapshot(sock, remote_dir)
                    if not ok:
                        consec_failures += 1
                        _close_control_master(sock)
                        time.sleep(min(30.0, 3.0 * consec_failures))
                        continue

                    consec_failures = 0
                    if sig != last_sig:
                        rc = _rsync_via_socket(sock, remote_dir, local_dir, timeout_sec, quiet=True)
                        if rc in (0, 23, 24):
                            last_sig = sig
                            _print_counts(local_dir)
                        else:
                            print(f'[{time.strftime("%H:%M:%S")}] rsync interrupted (code {rc}); will retry immediately.', flush=True)
                            _close_control_master(sock)
                            time.sleep(2.0)
                            continue

                    if done and not alive:
                        _rsync_via_socket(sock, remote_dir, local_dir, timeout_sec, quiet=True)
                        _print_counts(local_dir)
                        print(f'[{time.strftime("%H:%M:%S")}] Remote prepare_local_data finished (All done!). Exiting stream sync.', flush=True)
                        return 0

                    time.sleep(poll_seconds)
                except Exception as exc:
                    consec_failures += 1
                    print(f'[{time.strftime("%H:%M:%S")}] Stream sync error ({exc}); retrying in 5s...', flush=True)
                    _close_control_master(sock)
                    time.sleep(5.0)
        finally:
            _close_control_master(sock)
        return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', default='chess-data')
    p.add_argument('--remote-dir', default='/content/data-v3')
    p.add_argument('--local-dir', type=Path, default=ROOT / 'data/fresh-v3-colab')
    p.add_argument('--identity', type=Path, default=DEFAULT_KEY)
    p.add_argument('--timeout', type=int, default=600)
    p.add_argument('--show-log', action='store_true')
    p.add_argument('--stream', action='store_true', help='Continuously stream new shards over a persistent SSH tunnel')
    p.add_argument('--poll-seconds', type=float, default=5.0, help='Remote check interval in --stream mode')
    args = p.parse_args()
    if args.stream:
        raise SystemExit(
            stream_loop(
                session=args.session,
                remote_dir=args.remote_dir,
                local_dir=args.local_dir,
                identity=args.identity,
                timeout_sec=args.timeout,
                poll_seconds=args.poll_seconds,
            )
        )
    raise SystemExit(
        pull_once(
            session=args.session,
            remote_dir=args.remote_dir,
            local_dir=args.local_dir,
            identity=args.identity,
            timeout_sec=args.timeout,
            show_log=args.show_log,
        )
    )


if __name__ == '__main__':
    main()
