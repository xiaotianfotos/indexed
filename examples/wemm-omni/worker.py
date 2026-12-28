"""Standalone Windows B70 example for Indexed project mode."""
import argparse
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import select
import socket
import subprocess
import sys
import tempfile
import threading
import time

from encoder import Encoder, claim_device, configure


class Worker(HTTPServer):
    # Run one request at a time. No concurrent model copies or unbounded job queue.
    allow_reuse_address = False

    def __init__(self, port, token, encoder):
        if not re.fullmatch(rb"[A-Za-z0-9_-]{32,128}", token):
            raise ValueError("Expected an ephemeral key of 32-128 URL-safe characters")
        self.authorization = b"Bearer " + token
        self.encoder = encoder
        self.stopping = threading.Event()
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Never log URLs, queries, authorization or media.

    def handle(self):
        self.start = time.monotonic()
        self.connection.settimeout(15)
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            pass

    def reply(self, status, data):
        body = json.dumps(data, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        return (self.headers.get_all("Host") == [f"127.0.0.1:{self.server.server_port}"]
                and "Origin" not in self.headers
                and len(self.headers.get_all("Authorization", [])) == 1
                and hmac.compare_digest(self.headers["Authorization"].encode(), self.server.authorization))

    def do_GET(self):
        if not self.authorized():
            return self.reply(403, {"error": "denied"})
        if self.path != "/v1/info":
            return self.reply(404, {"error": "unknown"})
        self.reply(200, self.server.encoder.info)

    def do_POST(self):
        if not self.authorized():
            return self.reply(403, {"error": "denied"})
        if self.path != "/v1/embed":
            return self.reply(404, {"error": "unknown"})
        size = self.headers.get("Content-Length", "")
        if (not re.fullmatch(r"[0-9]{1,8}", size) or not 0 < int(size) <= 12 * 1024 * 1024
                or self.headers.get_all("Content-Length") != [size] or "Transfer-Encoding" in self.headers
                or self.headers.get_content_type() != "application/json"):
            return self.reply(413, {"error": "request size or type"})
        try:
            data = json.loads(self.rfile.read(int(size)))
            op, timeout, dim = data["operationId"], data["timeoutMs"], data["dimension"]
            info = self.server.encoder.info
            if (not isinstance(op, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", op)
                    or self.headers.get_all("x-request-id") != [op]
                    or type(timeout) is not int or not 0 < timeout <= 600_000
                    or type(dim) is not int or dim not in info["dimensions"]
                    or data["model"] != info["model"] or data["fingerprint"] != info["fingerprint"]
                    or not isinstance(data["input"], dict)):
                raise ValueError("Invalid request")
            deadline = self.start + timeout / 1000

            def check():
                if self.server.stopping.is_set() or time.monotonic() >= deadline:
                    raise TimeoutError
                if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                    raise ConnectionAbortedError

            check()
            vector = self.server.encoder.encode(data["input"], dim, check)
            check()  # An in-flight XPU kernel cannot be preempted. Discard late output.
        except TimeoutError:
            return self.reply(504, {"error": "deadline"})
        except ConnectionError:
            return
        except (KeyError, TypeError, ValueError, RecursionError, OverflowError):
            return self.reply(422, {"error": "invalid input or model identity"})
        except Exception as error:
            print("Inference failed:", type(error).__name__, file=sys.stderr, flush=True)
            return self.reply(500, {"error": "inference failed"})
        self.reply(200, dict(model=info["model"], fingerprint=info["fingerprint"], dimension=dim,
                             operationId=op, vector=vector))


def run_shell(server, token, root):
    # Only the child shell inherits the generated credential and ephemeral search cache.
    with tempfile.TemporaryDirectory(dir=root / "cache", prefix="indexed-query-") as cache:
        env = dict(os.environ, INDEXED_WEMM_PORT=str(server.server_port),
                   INDEXED_WEMM_TOKEN=token.decode("ascii"), INDEXED_PROJECT_SESSION_CACHE=cache)
        shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        print("Indexed ready. Run project commands here. Type exit to release the B70.", flush=True)
        subprocess.run([str(shell), "-NoLogo", "-NoProfile"], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Trusted data root containing models/ and cache/")
    parser.add_argument("--port", type=int, default=0, help="Loopback port (default: auto)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shell", action="store_true", help="Start a PowerShell session with an ephemeral key")
    mode.add_argument("--token-stdin", action="store_true", help="Read a key line from a trusted parent, stop at EOF")
    args = parser.parse_args()
    if os.name != "nt" or sys.version_info < (3, 12):
        parser.error("Use Windows x64 and Python 3.12 with the PyTorch XPU build")
    if args.port != 0 and not 1024 <= args.port <= 65535:
        parser.error("Use port 0 or 1024-65535")
    token = secrets.token_hex(32).encode() if args.shell else sys.stdin.buffer.readline(131).rstrip(b"\r\n")
    if not re.fullmatch(rb"[A-Za-z0-9_-]{32,128}", token):
        parser.error("Missing or invalid session key")
    root = args.root.resolve()
    configure(root)
    with claim_device(root), Worker(args.port, token, Encoder(root)) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2})
        thread.start()
        try:
            print("READY", json.dumps(dict(server.encoder.info, port=server.server_port)), flush=True)
            if args.shell:
                run_shell(server, token, root)
            else:
                sys.stdin.buffer.read(1)
        finally:
            server.stopping.set()
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit(str(error))
