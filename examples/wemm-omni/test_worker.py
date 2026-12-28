"""Loopback contract tests. Run with Python 3.12+, no model or GPU required."""
import base64
from http.client import HTTPConnection
import json
from pathlib import Path
import secrets
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from encoder import fingerprint, media_input
from model_files import manifest, MODEL, prepare, REPO
from worker import Worker


class Fixture:
    info = dict(model=MODEL, fingerprint="a" * 64, dimensions=[64, 4096])

    def encode(self, media, dimension, check):
        media_input(media)
        if media["data"] == "slow":
            time.sleep(0.03)
        check()
        return base64.b64encode(bytes(4 * dimension)).decode("ascii")


class Tests(unittest.TestCase):
    def setUp(self):
        key = secrets.token_hex(32)
        self.auth = {"Authorization": "Bearer " + key, "Content-Type": "application/json", "x-request-id": "op-1"}
        self.data = dict(model=MODEL, fingerprint=Fixture.info["fingerprint"], dimension=64, operationId="op-1",
                         timeoutMs=10_000, input=dict(type="text", data="project"))
        self.server = Worker(0, key.encode(), Fixture())
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.01,))
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def request(self, data=None, headers=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            auth = {**self.auth, **(headers or {})}
            if data is None:
                conn.request("GET", "/v1/info", headers=auth)
            else:
                conn.request("POST", "/v1/embed", json.dumps(data).encode(), auth)
            response = conn.getresponse()
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_contract(self):
        self.assertEqual(self.request(), (200, Fixture.info))
        status, data = self.request(self.data)
        self.assertEqual(status, 200)
        for key in ("dimension", "fingerprint", "model", "operationId"):
            self.assertEqual(data[key], self.data[key])
        self.assertEqual(len(base64.b64decode(data["vector"])), 256)

    def test_access(self):
        for headers in ({"Host": "localhost"}, {"Origin": "null"}, {"Authorization": ""}):
            for data in (None, self.data):
                self.assertEqual(self.request(data, headers)[0], 403)
        for headers in ({"Content-Length": "13000000"}, {"Content-Type": "text/plain"},
                        {"Transfer-Encoding": "chunked"}):
            self.assertEqual(self.request(self.data, headers)[0], 413)

    def test_reject_invalid_inputs(self):
        for key, value in (("model", "other"), ("dimension", True), ("dimension", 4),
                           ("operationId", "other"), ("fingerprint", "b" * 64),
                           ("timeoutMs", -1), ("timeoutMs", 600_001), ("timeoutMs", 0.5)):
            self.assertEqual(self.request({**self.data, key: value})[0], 422)
        for media in ({"type": "url", "data": "file:///sample"}, {"type": "audio", "data": "AQ=="},
                      {"type": "video", "seconds": 1, "data": []}, {"type": "text", "data": ""}):
            self.assertEqual(self.request(dict(self.data, input=media))[0], 422)

    def test_discards_expired_output(self):
        slow = dict(self.data, timeoutMs=15, input={"type": "text", "data": "slow"})
        self.assertEqual(self.request(slow), (504, {"error": "deadline"}))
        self.assertEqual(self.request(self.data)[0], 200)

    def test_snapshot_identity(self):
        self.assertEqual(len(manifest()), 28)
        self.assertEqual(fingerprint("2.14.0+xpu", "5.11.0"),
                         "ed9eac7fd89421e501379b3f64d27ba17f9650da73136ac84c5bd62b90657e66")
        self.assertNotEqual(fingerprint("2.14.0+xpu", "5.11.0"), fingerprint("2.14.0+xpu", "other"))

    def test_offline_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp, patch("model_files.fetch") as fetch:
            root = Path(temp)
            directory = root / "models" / REPO
            directory.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "Missing"):
                prepare(root)
            file = directory / next(iter(manifest()))
            file.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare(root, download=True)
            (directory / "unexpected.py").touch()
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                prepare(root)
            fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
