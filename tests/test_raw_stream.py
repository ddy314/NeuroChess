from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import shutil
import threading

import pytest

zstandard = pytest.importorskip('zstandard')

from scripts.raw_stream import DiskBufferedZstd


@pytest.mark.skipif(shutil.which('zstd') is None, reason='zstd is unavailable')
def test_download_resumes_after_connection_loss_and_reuses_complete_prefix(tmp_path):
    decoded = b'hello chess\n' * 90_000
    compressed = zstandard.ZstdCompressor().compress(decoded)
    offset = len(compressed) // 2
    requests = []
    etag = '"v1"'

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            requests.append('HEAD')
            self.send_response(200)
            self.send_header('ETag', etag)
            self.send_header('Content-Length', len(compressed))
            self.end_headers()

        def do_GET(self):
            wanted = self.headers.get('Range')
            requests.append(wanted)
            self.send_response(206 if wanted else 200)
            self.send_header('ETag', etag)
            if wanted:
                assert wanted == f'bytes={offset}-'
                assert self.headers['If-Range'] == etag
                self.send_header('Content-Range', f'bytes {offset}-{len(compressed)-1}/{len(compressed)}')
            self.send_header('Content-Length', len(compressed) - (offset if wanted else 0))
            self.end_headers()
            self.wfile.write(compressed[offset:] if wanted else compressed[:offset])

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}/fixture.zst'
            for _ in range(2):
                stream = DiskBufferedZstd(url, tmp_path, ahead_mib=1)
                try:
                    assert stream.proc.stdout.read() == decoded
                    assert stream.proc.wait(timeout=5) == 0
                    assert stream.error is None
                finally:
                    stream.stop()
            assert requests == [None, f'bytes={offset}-', 'HEAD']
        finally:
            server.shutdown()


@pytest.mark.skipif(shutil.which('zstd') is None, reason='zstd is unavailable')
def test_producer_reads_ahead_while_decoder_output_is_idle(tmp_path):
    import random
    from functools import partial
    from http.server import SimpleHTTPRequestHandler

    from scripts.raw_stream import MIB

    decoded = random.Random(42).randbytes(5 * MIB)
    compressed = zstandard.ZstdCompressor().compress(decoded)
    (tmp_path / 'source.zst').write_bytes(compressed)
    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}/source.zst'
            stream = DiskBufferedZstd(url, tmp_path / 'cache', ahead_mib=1)
            try:
                with stream.changed:
                    assert stream.changed.wait_for(lambda: stream.downloaded - stream.fed == MIB, timeout=5)
                    assert stream.downloaded < len(compressed)
                assert stream.proc.stdout.read() == decoded
                assert stream.proc.wait(timeout=5) == 0
            finally:
                stream.stop()
        finally:
            server.shutdown()
