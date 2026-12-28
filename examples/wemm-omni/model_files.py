"""Fetch the pinned ModelScope files on explicit request. Serving is offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

MODEL = "WeMM-Embedding-Omni-9B"
REPO = "WeChat-Vision/" + MODEL
COMMIT = "6e3953a9f34a234da7f73287cfc76fdc711d32bc"
REVISION = "1b353aaaff2661ad806a3f9a574eda751adf8073bc87abbe1c3d7ad3950f3f3a"
EXTRAS = {".gitattributes", "assets", "README.md", "LICENSE", "requirements-inference.txt"}
MAX_FILE_BYTES = 5_000_000_000


def manifest():
    # Pin the canonical LF file even when Git has checked out Windows line endings.
    raw = Path(__file__).with_name("wemm-9b.pins.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != REVISION:
        raise ValueError("The model manifest has changed")
    return json.loads(raw)


class HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("Refusing a non-HTTPS model redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(target, expected):
    params = urlencode({"Revision": COMMIT, "FilePath": target.name})
    url = f"https://www.modelscope.cn/api/v1/models/{REPO}/repo?{params}"
    digest = hashlib.sha256()
    size = 0
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
        partial = Path(out.name)
    try:
        with build_opener(HTTPSRedirect()).open(url, timeout=120) as response, partial.open("wb") as out:
            while chunk := response.read(4 * 1024 * 1024):
                size += len(chunk)
                if size > MAX_FILE_BYTES:
                    raise ValueError("Download too large")
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Download checksum mismatch: {target.name}")
        # Publish only complete verified bytes. Never replace another download.
        os.link(partial, target)
    finally:
        partial.unlink(missing_ok=True)


def prepare(root, *, download=False):
    directory = root / "models" / REPO
    if download:
        directory.mkdir(parents=True, exist_ok=True)
    pins = manifest()
    if not directory.is_dir() or directory.is_symlink() or directory.is_junction():
        raise ValueError("Expected a local model folder. Check --root or run model_files.py --download")
    for path in directory.iterdir():
        if path.is_symlink() or path.is_junction() or path.name not in pins and path.name not in EXTRAS:
            raise ValueError(f"Unexpected entry in the model folder: {path.name}")
    for name, sha in pins.items():
        path = directory / name
        if download and not path.exists():
            print("Downloading", name, flush=True)
            fetch(path, sha)
            continue
        if not path.is_file():
            raise ValueError(f"Missing model file: {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"Model checksum mismatch: {name}")
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Trusted data root containing models/ and cache/")
    parser.add_argument("--download", action="store_true", help="Download only missing files from ModelScope")
    args = parser.parse_args()
    try:
        print("Verified", REPO, REVISION, prepare(args.root.resolve(), download=args.download))
    except (ValueError, OSError) as error:
        raise SystemExit(str(error))
