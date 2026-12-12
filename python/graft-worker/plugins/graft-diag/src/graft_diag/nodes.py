"""Diagnostic nodes. Declarations only record; the bodies are small on purpose."""

from __future__ import annotations

import ctypes
import hashlib
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

import graft as lx
from graft import In, Out



@lx.node(
    id="Echo", title="Echo",
    category="diagnostics/probes", description="Return the input unchanged (inline values round trip).",
    type_params={"T": lx.tvar("Int", "Float", "String", "Bool")},
    inputs=[In("value", "T")], outputs=[Out("value", "T")], device="cpu",
)
def echo(ctx: lx.Context, *, value):
    ctx.log.info("echo %r", value)
    return {"value": value}


@lx.node(
    id="Sleep", title="Sleep",
    category="diagnostics/faults", description="Sleep in equal slices, reporting progress and checking for cancel between slices.",
    inputs=[
        In("seconds", "Float", default=1.0, min=0.0, max=3600.0),
        In("steps", "Int", default=10, min=1, max=10000),
    ],
    outputs=[Out("elapsed", "Float")], device="cpu",
)
def sleep(ctx: lx.Context, *, seconds, steps):
    start = time.monotonic()
    for i in range(steps):
        ctx.check_cancelled()
        time.sleep(seconds / steps)
        ctx.progress(i + 1, steps, "other", f"slept {i + 1}/{steps}")
    return {"elapsed": round(time.monotonic() - start, 3)}


def _libc() -> ctypes.CDLL:
    return ctypes.cdll.msvcrt if sys.platform == "win32" else ctypes.CDLL(None)


@lx.node(
    id="PrintSpam", title="Print spam",
    category="diagnostics/faults", description="Write lines to stdout from Python (print and sys.stdout.write) and from C (puts). "
                "The worker's protocol frames must stay intact.",
    inputs=[
        In("lines", "Int", default=1000, min=1, max=1000000),
        In("width", "Int", default=80, min=1, max=100000),
        In("source", "String", default="both", choices=["python", "c", "both"]),
    ],
    outputs=[Out("written", "Int")], device="cpu",
)
def print_spam(ctx: lx.Context, *, lines, width, source):
    libc = _libc() if source in ("c", "both") else None
    for i in range(lines):
        text = f"spam {i:08d} ".ljust(width, "x")
        if source in ("python", "both"):
            print(text)
            sys.stdout.write(text + "\n")
        if libc is not None:
            libc.puts(text.encode())
        if i % 256 == 0:
            ctx.check_cancelled()
    if libc is not None:
        libc.fflush(None)
    return {"written": lines}


@lx.node(
    id="Crash", title="Crash",
    category="diagnostics/faults", description="Fail on purpose: a raised exception, a bad input, out of memory, a hard exit, abort, "
                "a segmentation fault or SIGKILL (the last four kill the worker process).",
    inputs=[
        In("mode", "String", default="exception",
           choices=["exception", "user_error", "dependency", "out_of_memory", "exit", "abort", "segfault", "sigkill"]),
        In("after_steps", "Int", default=0, min=0, max=100000, description="Report this many progress steps first."),
    ],
    outputs=[Out("never", "Int")], device="cpu",
)
def crash(ctx: lx.Context, *, mode, after_steps):
    for i in range(after_steps):
        ctx.progress(i + 1, after_steps, "other")
        time.sleep(0.01)
    print(f"crashing with mode {mode}", flush=True)
    if mode == "exception":
        raise RuntimeError("diagnostic crash")
    if mode == "user_error":
        raise lx.UserError("diagnostic bad input")
    if mode == "dependency":
        raise lx.Dependency("diagnostic missing package")
    if mode == "out_of_memory":
        raise MemoryError("diagnostic out of memory")
    if mode == "exit":
        os._exit(17)
    if mode == "abort":
        os.abort()
    if mode == "segfault":
        ctypes.string_at(0)
    if mode == "sigkill":
        os.kill(os.getpid(), getattr(signal, "SIGKILL", signal.SIGTERM))
    return {"never": 0}


@lx.node(
    id="Hang", title="Hang",
    category="diagnostics/faults", description="Ignore cancel and keep running: the host must kill the worker after its grace period.",
    inputs=[In("seconds", "Float", default=3600.0, min=0.0, max=86400.0)],
    outputs=[Out("elapsed", "Float")], device="cpu",
)
def hang(ctx: lx.Context, *, seconds):
    start = time.monotonic()
    print("hanging (cancel is ignored)", flush=True)
    while time.monotonic() - start < seconds:
        time.sleep(0.05)
    return {"elapsed": round(time.monotonic() - start, 3)}


def _moving_latent(size: int, step: int, total: int) -> np.ndarray:
    """A [1, 4, size, size] pattern that sharpens as `step` approaches `total`."""
    axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    t = step / max(total, 1)
    rings = np.cos(8.0 * np.hypot(x, y) * (0.3 + t) - 6.0 * t)
    noise = np.random.default_rng(step).standard_normal((size, size)).astype(np.float32)
    base = (1.0 - t) * noise + t * rings
    return np.stack([base, np.roll(base, size // 7, 0), np.roll(base, size // 5, 1), x * y], 0)[None].astype(np.float32)


@lx.node(
    id="ProgressPreview", title="Progress and preview",
    category="diagnostics/probes", description="Emit progress and throttled previews for N steps, then return an image.",
    inputs=[
        In("steps", "Int", default=40, min=1, max=100000),
        In("delay_ms", "Float", default=20.0, min=0.0, max=10000.0),
        In("size", "Int", default=128, min=8, max=2048),
    ],
    outputs=[Out("image", "Image")], device="cpu",
)
def progress_preview(ctx: lx.Context, *, steps, delay_ms, size):
    cb = ctx.step_callback(steps, arch="diag")
    for i in range(steps):
        time.sleep(delay_ms / 1000.0)
        cb(i, _moving_latent(size, i + 1, steps))
    rgb = np.clip(_moving_latent(size, steps, steps)[0, :3].transpose(1, 2, 0) * 0.5 + 0.5, 0, 1)
    return {"image": lx.ImageValue(rgb[None].astype(np.float32))}


@lx.node(
    id="NoiseHash", title="Noise hash",
    category="diagnostics/probes", description="Draw ctx.noise(seed, shape, start_index) and report the SHA-256 of the batch and of each item.",
    inputs=[
        In("seed", "Seed", default=lx.seed("fixed", 1234)),
        In("batch", "Int", default=4, min=1, max=64),
        In("channels", "Int", default=4, min=1, max=64),
        In("height", "Int", default=128, min=8, max=1024),
        In("width", "Int", default=128, min=8, max=1024),
        In("start_index", "Int", default=0, min=0, max=1000),
    ],
    outputs=[Out("hash", "String"), Out("item_hashes", "String")], device="cpu",
)
def noise_hash(ctx: lx.Context, *, seed, batch, channels, height, width, start_index):
    t = ctx.noise(seed, (batch, channels, height, width), start_index=start_index).cpu().contiguous()
    raw = lambda x: x.numpy().tobytes()  # noqa: E731
    items = [hashlib.sha256(raw(t[i])).hexdigest() for i in range(batch)]
    return {"hash": hashlib.sha256(raw(t)).hexdigest(), "item_hashes": ",".join(items)}


LOADER = "graft.diag.fake"


@lx.model_loader(LOADER)
def _load_fake(descriptor):
    """Rebuild a fake model from its descriptor (after a worker restart or a drop to the mmap tier)."""
    return {"weights": descriptor["name"]}


def _fake_descriptor(name: str, size_mb: int) -> dict:
    key = f"diag:{name}:{size_mb}"
    return {"loader": LOADER, "key": key, "arch": "diag", "name": name, "bytes": size_mb * 1024 * 1024}


@lx.node(
    id="FakeModelLoad", title="Fake model load",
    category="diagnostics/models", description="Pretend to load a model of a given size: reports load progress and registers it with the model manager. "
                "The descriptor names a loader, so the model can be rebuilt after a restart or a drop to the mmap tier.",
    inputs=[
        In("name", "String", default="fake-model"),
        In("size_mb", "Int", default=512, min=1, max=1000000),
        In("load_ms", "Int", default=400, min=0, max=600000),
    ],
    outputs=[Out("model", "Model<diag>")], device="cpu", models=[],
)
def fake_model_load(ctx: lx.Context, *, name, size_mb, load_ms):
    live = {"ctx": ctx}  # the loader may run again in a later task; it must not report into this one

    def load():
        c = live["ctx"]
        shards = 8
        for i in range(shards):
            if c is not None:
                c.check_cancelled()
            time.sleep(load_ms / 1000.0 / shards)
            if c is not None:
                c.progress(i + 1, shards, "load", f"shard {i + 1}/{shards}")
        return _load_fake(descriptor)

    descriptor = _fake_descriptor(name, size_mb)
    ctx.models.get(descriptor["key"], load=load, bytes_hint=descriptor["bytes"], label=name, arch="diag")
    live["ctx"] = None
    return {"model": lx.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch="diag")}


@lx.node(
    id="FakeModelUse", title="Fake model use",
    category="diagnostics/models", description="Use a model produced by FakeModelLoad (a resident value) while it is pinned.",
    inputs=[In("model", "Model<diag>")], outputs=[Out("label", "String"), Out("tier", "String")], device="cpu", models=["model"],
)
def fake_model_use(ctx: lx.Context, *, model):
    entry = ctx.models.materialize(model)
    with ctx.models.use(entry):
        ctx.progress(1, 1, "encode")
        return {"label": f"{entry.label}:{entry.module['weights']}:pinned", "tier": entry.tier}


@lx.node(
    id="FakeModelPressure", title="Fake model pressure",
    category="diagnostics/models", description="Pin one model, then load more models while it is in use: the model manager must evict others to stay within "
                "its budgets and must never touch the pinned one.",
    inputs=[
        In("model", "Model<diag>"),
        In("others", "Int", default=3, min=1, max=64),
        In("size_mb", "Int", default=256, min=1, max=1000000),
    ],
    outputs=[Out("report", "String")], device="cpu", models=["model"],
)
def fake_model_pressure(ctx: lx.Context, *, model, others, size_mb):
    pinned = ctx.models.materialize(model)
    with ctx.models.use(pinned):
        loaded = []
        for i in range(others):
            d = _fake_descriptor(f"pressure-{i}", size_mb)
            loaded.append(ctx.models.get(d["key"], load=lambda d=d: _load_fake(d), bytes_hint=d["bytes"], label=d["name"], arch="diag"))
        during = f"pinned {pinned.label} stayed in {pinned.tier}; others: " + ", ".join(f"{e.label}={e.tier}" for e in loaded)
    return {"report": during}


def _sha256_of(tensor) -> str:
    """SHA-256 of a tensor's bytes (contiguous, row-major), without copying them."""
    import torch

    return hashlib.sha256(memoryview(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())).hexdigest()


@lx.node(
    id="TensorSource", title="Tensor source",
    category="diagnostics/probes", description="A deterministic float32 image [1, side, side, 3] (CPU generator, seeded) kept resident, with the "
                "SHA-256 of its bytes. Source of the transfer evidence: the host exports it and compares digests.",
    inputs=[
        In("seed", "Int", default=1, min=0, max=2**31),
        In("side", "Int", default=512, min=1, max=16384),
    ],
    outputs=[Out("image", "Image"), Out("sha256", "String"), Out("bytes", "Int")], device="cpu",
)
def tensor_source(ctx: lx.Context, *, seed, side):
    import torch

    tensor = torch.rand((1, side, side, 3), generator=ctx.generator(seed), dtype=torch.float32)
    return {"image": lx.ImageValue(tensor), "sha256": _sha256_of(tensor), "bytes": tensor.numel() * 4}


@lx.node(
    id="TensorDigest", title="Tensor digest",
    category="diagnostics/probes", description="SHA-256 and shape of an image the host imported (the other half of the transfer evidence).",
    inputs=[In("image", "Image")], outputs=[Out("sha256", "String"), Out("shape", "String")], device="cpu",
)
def tensor_digest(ctx: lx.Context, *, image):
    return {"sha256": _sha256_of(image.tensor), "shape": "x".join(str(d) for d in image.tensor.shape)}


@lx.node(
    id="SavePng", title="Save PNG",
    category="diagnostics/probes", output_node=True,
    description="Write the first image of a batch as a PNG under the sink's output folder.",
    inputs=[In("image", "Image")], outputs=[Out("file", "File<image/png>")], device="cpu",
)
def save_png(ctx: lx.Context, *, image):
    from graft_worker import png, preview

    sink = ctx.sink()
    if sink is None:
        raise lx.UserError("SavePng is an output node; the host gave it no sink")
    w, h, rgb = preview.image_rgb(image.tensor, 1 << 20)
    folder = Path(sink["output_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    path = png.write_png(folder / f"{sink['filename_prefix']}_{ctx.task_id}.png", w, h, rgb)
    return {"file": ctx.emit_file(path, "image/png", meta={"width": w, "height": h})}
