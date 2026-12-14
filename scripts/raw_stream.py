"""Download compressed input ahead of the decoder, with a bounded disk queue."""
from __future__ import annotations

import fcntl
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

MIB = 1024 * 1024
TIMEOUT = 15


def _open(url, cancelled, headers=None, *, method=None):
    request = Request(url, headers={**(headers or {}), 'Accept-Encoding': 'identity'}, method=method)
    delay = 2
    for attempt in range(4):
        if cancelled.is_set():
            raise InterruptedError('Download stopped')
        try:
            return urlopen(request, timeout=TIMEOUT)
        except HTTPError as error:
            with error:
                if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                    raise
                retry_after = error.headers.get('Retry-After', '')
                delay_for = max(delay, int(retry_after)) if retry_after.isdecimal() else delay
                print(f'  [download] HTTP {error.code}; retry in {delay_for}s', flush=True)
                if delay_for > 60:
                    raise
            cancelled.wait(delay_for)
            delay *= 2


def _identity(headers):
    etag = headers.get('ETag')
    if etag and not etag.startswith('W/'):
        return etag
    return headers.get('Last-Modified')


class DiskBufferedZstd:
    """One HTTP producer, one decoder feeder, and a resumable compressed prefix."""

    def __init__(self, url, cache_dir, ahead_mib):
        if ahead_mib < 1:
            raise ValueError('Download read-ahead must be at least 1 MiB')
        self.url = url
        self.limit = ahead_mib * MIB
        self.temp = tempfile.TemporaryDirectory(prefix='neurochess-download-') if cache_dir is None else None
        directory = Path(self.temp.name) if self.temp else Path(cache_dir)
        directory.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(url.encode()).hexdigest()
        self.path = directory / (key + '.part')
        self.metadata = directory / (key + '.json')
        self.lock = (directory / (key + '.lock')).open('a+b')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.proc = subprocess.Popen(['zstd', '-dc'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         bufsize=MIB, start_new_session=True)
        except BaseException:
            self.lock.close()
            raise
        self.changed = threading.Condition()
        self.cancelled = threading.Event()
        self.downloaded = self.fed = 0
        self.stopped = self.done = False
        self.error = None
        self.threads = [threading.Thread(target=job, daemon=True) for job in (self._produce, self._feed)]
        for thread in self.threads:
            thread.start()

    def _previous(self):
        if not self.path.is_file() or not self.metadata.is_file():
            return 0, None, None
        previous = json.loads(self.metadata.read_text())
        offset = self.path.stat().st_size
        if not offset or not previous['identity']:
            return 0, None, None
        try:
            with _open(self.url, self.cancelled, method='HEAD') as response:
                if (_identity(response.headers) == previous['identity']
                        and response.headers.get('Content-Length') == str(previous['total'])
                        and offset <= previous['total']):
                    return offset, previous['identity'], previous['total']
        except HTTPError as error:
            if error.code not in (405, 501):
                raise
        return 0, None, None

    def _request(self, offset, identity, total):
        headers = {'Range': f'bytes={offset}-', 'If-Range': identity} if offset else {}
        response = _open(self.url, self.cancelled, headers)
        if offset:
            content_range = response.headers.get('Content-Range', '')
            expected = f'bytes {offset}-{total - 1}/{total}'
            if (response.status != 206 or content_range != expected
                    or _identity(response.headers) != identity):
                response.close()
                raise ValueError('Source changed or refused the compressed-prefix resume')
        elif response.status != 200:
            response.close()
            raise ValueError('Expected a full HTTP response for a new compressed source')
        return response

    def _produce(self):
        stamp = time.monotonic()
        interval_bytes = 0
        try:
            offset, identity, total = self._previous()
            if offset:
                print(f'  [download] Resuming from {offset / MIB:.1f} MiB cached', flush=True)
            else:
                # Invalidate the prior metadata before replacing the byte prefix.
                self.metadata.unlink(missing_ok=True)
                self.path.write_bytes(b'')
            with self.changed:
                self.downloaded = offset
                self.changed.notify_all()
            retries = 0
            with self.path.open('ab', buffering=0) as output:
                while total is None or offset < total:
                    with self.changed:
                        if self.stopped:
                            break
                    try:
                        with self._request(offset, identity, total) as response:
                            if offset == 0:
                                identity = _identity(response.headers)
                                length = response.headers.get('Content-Length', '')
                                total = int(length) if length.isdecimal() else None
                                temporary = self.metadata.with_suffix('.tmp')
                                temporary.write_text(json.dumps(dict(identity=identity, total=total)))
                                temporary.replace(self.metadata)
                            while True:
                                with self.changed:
                                    if not self.stopped and offset - self.fed >= self.limit:
                                        print('  [download] Read-ahead full; waiting for decoder', flush=True)
                                        waited = time.monotonic()
                                        self.changed.wait_for(lambda: self.stopped or offset - self.fed <= self.limit // 2)
                                        stamp += time.monotonic() - waited
                                    if self.stopped:
                                        break
                                    size = min(MIB, self.limit - (offset - self.fed))
                                chunk = response.read1(size)
                                if not chunk:
                                    if total is not None and offset != total:
                                        raise OSError(f'Unexpected HTTP EOF at {offset}/{total}')
                                    break
                                if total is not None and offset + len(chunk) > total:
                                    raise ValueError('HTTP source exceeded its declared size')
                                if output.write(chunk) != len(chunk):
                                    raise ValueError('Short write to the compressed download cache')
                                offset += len(chunk)
                                interval_bytes += len(chunk)
                                now = time.monotonic()
                                if now - stamp >= 10:
                                    print(f'  [download] {offset / MIB:.1f} MiB on disk; '
                                          f'{interval_bytes / MIB / (now - stamp):.1f} MiB/s', flush=True)
                                    interval_bytes, stamp = 0, now
                                with self.changed:
                                    self.downloaded = offset
                                    self.changed.notify_all()
                            break
                    except (OSError, HTTPException) as error:
                        if isinstance(error, HTTPError) or retries >= 3 or (offset and (identity is None or total is None)):
                            raise
                        retries += 1
                        print(f'  [download] Retry at byte {offset}: {error}', flush=True)
                        self.cancelled.wait(retries)
        except Exception as error:
            with self.changed:
                if not self.stopped:
                    self.error = error
                    print(f'  [download] Failed: {error}', flush=True)
        finally:
            with self.changed:
                self.done = True
                self.changed.notify_all()

    def _feed(self):
        try:
            with self.changed:
                self.changed.wait_for(lambda: self.downloaded or self.done or self.stopped)
                if not self.downloaded or self.stopped:
                    return
            with self.path.open('rb', buffering=0) as source:
                while True:
                    with self.changed:
                        self.changed.wait_for(lambda: self.stopped or self.done or self.downloaded > self.fed)
                        if self.stopped or self.downloaded == self.fed:
                            break
                        size = min(MIB, self.downloaded - self.fed)
                    chunk = source.read(size)
                    self.proc.stdin.write(chunk)
                    with self.changed:
                        self.fed += len(chunk)
                        self.changed.notify_all()
                self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass

    def stop(self):
        with self.changed:
            self.stopped = True
            self.cancelled.set()
            self.changed.notify_all()
        if self.proc.poll() is None:
            self.proc.terminate()
        self.proc.wait()
        for thread in self.threads:
            thread.join()
        self.lock.close()
        if self.temp:
            self.temp.cleanup()
