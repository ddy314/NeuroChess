#!/usr/bin/env python3
"""One-click launcher for local NeuroChess training + live web monitoring dashboard."""
from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.local_dashboard import start_dashboard_server


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'All additional flags (e.g. --precision fp8 --compile --surgery-ffn 2688 '
            '--steps 7500 --resume) are forwarded straight to scripts.train_local.'
        ),
    )
    p.add_argument('--data', type=Path, default=Path('data/fresh-v2'), help='Prepared dataset directory')
    p.add_argument('--out', type=Path, default=Path('output/run-v2-surgery'), help='Output checkpoints & logs directory')
    p.add_argument('--host', default='127.0.0.1', help='Dashboard bind host')
    p.add_argument('--port', type=int, default=18770, help='Preferred dashboard port (auto-increments if busy)')
    p.add_argument('--open', action='store_true', help='Open dashboard URL in default browser')
    p.add_argument('--no-dashboard', action='store_true', help='Run training without starting HTTP dashboard')
    p.add_argument('--exit-on-finish', action='store_true',
                   help='Exit automatically once training finishes instead of keeping dashboard alive')
    args, extra_args = p.parse_known_args()

    data_dir = args.data if args.data.is_absolute() else (ROOT / args.data)
    out_dir = args.out if args.out.is_absolute() else (ROOT / args.out)
    if not data_dir.exists():
        raise FileNotFoundError(f'Dataset directory does not exist: {data_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)

    server = None
    url = None
    if not args.no_dashboard:
        server, _thread, bound_port = start_dashboard_server(out_dir, host=args.host, port=args.port)
        url = f'http://{args.host}:{bound_port}'

    cmd = [sys.executable, '-u', '-m', 'scripts.train_local', '--data', str(data_dir), '--out', str(out_dir), *extra_args]
    log_path = out_dir / 'train.log'

    print('=' * 72, flush=True)
    if url:
        print(f'  监控面板地址 : {url}', flush=True)
    print(f'  输出日志路径 : {log_path}', flush=True)
    print(f'  启动训练命令 : {" ".join(shlex.quote(c) for c in cmd)}', flush=True)
    print('  提示         : 按一次 Ctrl+C 将在完成当前步后保存 last.pt 并优雅退出；连按两次强制终止', flush=True)
    print('=' * 72, flush=True)

    if url and args.open:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',
        errors='replace',
        bufsize=1,
        start_new_session=True,
    )

    sig_count = 0
    stop_dashboard = False
    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(signum, _frame):
        nonlocal sig_count, stop_dashboard
        sig_count += 1
        if proc.poll() is None:
            if sig_count == 1:
                print(
                    f'\n[launcher] 收到停止信号 ({signum})，通知训练进程完成当前步并保存 last.pt...（再按一次 Ctrl+C 强制退出）',
                    flush=True,
                )
                try:
                    proc.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    pass
            else:
                print('\n[launcher] 强制终止训练子进程...', flush=True)
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                stop_dashboard = True
        else:
            stop_dashboard = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    rc = 0
    try:
        with log_path.open('a', encoding='utf-8', buffering=1) as log_fp:
            header = f'\n=== Launched {time.strftime("%Y-%m-%d %H:%M:%S")} | cmd: {" ".join(cmd)} ===\n'
            log_fp.write(header)
            log_fp.flush()
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_fp.write(line)
                log_fp.flush()
        rc = proc.wait()

        if server is not None and not args.exit_on_finish and sig_count < 2:
            print(
                f'\n[launcher] 训练子进程已结束 (code={rc})。监控面板仍运行于 {url}，按 Ctrl+C 退出。',
                flush=True,
            )
            while not stop_dashboard:
                time.sleep(0.5)
    finally:
        signal.signal(signal.SIGINT, orig_sigint)
        signal.signal(signal.SIGTERM, orig_sigterm)
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        if server is not None:
            server.shutdown()
            server.server_close()

    sys.exit(rc)


if __name__ == '__main__':
    main()
