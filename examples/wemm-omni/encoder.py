"""Optional B70 encoder. The process loads one verified model on one XPU."""
import base64
import hashlib
import io
import json
import os
import time
from contextlib import contextmanager

from model_files import MODEL, REVISION, prepare


def configure(root):
    base = root / "cache" / "indexed-omni"
    for key, folder in {
        "TEMP": "tmp", "TMP": "tmp", "TMPDIR": "tmp", "XDG_CACHE_HOME": ".",
        "HF_HOME": "hf", "HF_MODULES_CACHE": "modules", "TORCH_HOME": "torch",
        "SYCL_CACHE_DIR": "sycl", "NEO_CACHE_DIR": "neo", "TRITON_CACHE_DIR": "triton",
        "TORCHINDUCTOR_CACHE_DIR": "inductor",
    }.items():
        path = base / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")


@contextmanager
def claim_device(root):
    # Shared by cooperating local B70 processes. Closing the file releases the lock.
    import msvcrt
    with (root / "cache" / "b70-test.lock").open("a+b") as slot:
        slot.seek(0)
        try:
            msvcrt.locking(slot.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Another process holds the B70 lock.")
        yield


def fingerprint(torch_version, transformers_version):
    versions = dict(torch=torch_version, transformers=transformers_version,
                    dtype="bfloat16", processor="official-sdpa-raw-v1")
    return hashlib.sha256((REVISION + json.dumps(versions, sort_keys=True)).encode()).hexdigest()


def jpeg(data):
    from PIL import Image, UnidentifiedImageError
    if not isinstance(data, str) or not 0 < len(data) <= 2_000_000:
        raise ValueError("Image size")
    try:
        with Image.open(io.BytesIO(base64.b64decode(data, validate=True)), formats=["JPEG"]) as image:
            if max(image.size) > 1024 or min(image.size) < 1:
                raise ValueError("Image dimensions")
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Invalid image") from error


def media_input(media):
    kind, data = media["type"], media["data"]
    if kind == "text" and isinstance(data, str) and 0 < len(data) <= 8192:
        return {"text": data}
    if kind == "image":
        return {"image": jpeg(data)}
    if kind == "audio" and isinstance(data, str):
        raw = base64.b64decode(data, validate=True)
        if not 2 <= len(raw) <= 16_000 * 2 * 61 or len(raw) % 2:
            raise ValueError("PCM length")
        import numpy as np
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
        return {"audio": pcm if len(pcm) >= 8000 else np.pad(pcm, (0, 8000 - len(pcm)))}
    if kind == "video" and isinstance(data, list) and 2 <= len(data) <= 12:
        seconds = media["seconds"]
        if type(seconds) not in (float, int) or not 0 < seconds <= 61:
            raise ValueError("Duration")
        return {"video": {
            "frames": [jpeg(frame) for frame in data],
            "frame_timestamps": [i * float(seconds) / len(data) for i in range(len(data))],
        }}
    raise ValueError("Unsupported media")


class Encoder:
    def __init__(self, root):
        start = time.monotonic()
        repo = prepare(root)
        verified = time.monotonic()
        print("Verified pinned ModelScope files. Loading the B70 encoder...", flush=True)
        import torch
        import transformers
        from transformers import AutoModel, AutoProcessor
        torch.set_num_threads(6)
        xpu = torch.xpu
        index = next((i for i in range(xpu.device_count()) if "B70" in xpu.get_device_name(i)), None)
        if index is None:
            raise SystemExit("B70 not found. Check the Intel driver and PyTorch XPU wheels.")
        xpu.set_device(index)
        if xpu.mem_get_info(index)[0] < 22 * 2**30:
            raise SystemExit("Free at least 22 GiB on the B70 before starting the worker.")
        self.device = torch.device("xpu", index)
        # The processor and model require custom Python from the pinned snapshot.
        options = dict(local_files_only=True, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(str(repo), **options)
        self.model = AutoModel.from_pretrained(
            str(repo), dtype=torch.bfloat16, attn_implementation="sdpa",
            use_safetensors=True, **options,
        ).eval().to(self.device)
        xpu.synchronize()
        if next(self.model.parameters()).device != self.device:
            raise RuntimeError("Unexpected execution device")
        self.info = dict(
            model=MODEL, fingerprint=fingerprint(torch.__version__, transformers.__version__),
            dimensions=json.loads((repo / "config.json").read_bytes())["mrl_dimensions"],
            gpu=xpu.get_device_name(index), device=str(self.device),
            verifiedS=round(verified - start, 3), loadS=round(time.monotonic() - verified, 3),
        )

    def encode(self, media, dimension, check):
        import numpy as np
        import torch
        inputs = media_input(media)
        check()
        with torch.inference_mode():
            batch = self.processor(**inputs)
            check()
            tensors = {key: value.to(self.device) for key, value in batch.items()}
            output = self.model(**tensors, dimension=dimension).embeddings.to("cpu", torch.float32)
            vector = output.numpy().reshape(-1)
        if vector.size != dimension or not np.isfinite(vector).all():
            raise RuntimeError("Invalid embedding")
        return base64.b64encode(vector.astype("<f4").tobytes()).decode("ascii")
