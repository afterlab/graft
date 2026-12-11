"""Transfer probe: what the worker does with valid and hostile transfer requests, over raw frames.

    python examples/transfer_probe.py <plugin dir> <scratch dir>   # the diagnostic plugin (needs a built manifest)

Exports a small image through every mode, imports it back, then sends imports that a hostile or buggy
host could send (path-like segment names, views outside the segment, bad dtypes, misaligned offsets,
out-of-order chunks, a bundle file outside the temp folder or behind a symlink). Each must be answered
with `req_error`, never crash the worker, and a later valid transfer must still work.
"""

import json
import os
import struct
import subprocess
import sys
import time
from multiprocessing import shared_memory
from pathlib import Path

import msgpack

PREFIX, WORKER = "pp", "w1"


def frame(obj) -> bytes:
    body = msgpack.packb(obj, use_bin_type=True)
    return struct.pack("<I", len(body)) + body


class Worker:
    def __init__(self, plugin: Path, scratch: Path) -> None:
        env = {**os.environ, "PYTHONNOUSERSITE": "1"}
        self.proc = subprocess.Popen([sys.executable, "-I", "-X", "utf8", "-m", "leaxer_worker"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0, env=env)
        self.scratch = scratch
        hello = self.read(120)
        print(f"hello: transfer={hello['transfer']}")
        manifest = json.loads((plugin / "leaxer-plugin.json").read_text())
        self.nodes = {n["id"]: n for n in manifest["nodes"]}
        self.plugin = manifest["name"], manifest["version"]
        self.send({"type": "init", "worker_id": WORKER, "env_id": "e", "plugins": [{"name": manifest["name"], "version": manifest["version"],
                   "root": str(plugin.resolve()), "manifest_hash": manifest["manifest_hash"]}],
                   "settings": {"device_index": 0, "memory_mode": "auto", "attention": "sdpa", "deterministic": False, "preview_method": "none"},
                   "dirs": {"temp": str(scratch / "temp"), "cache": str(scratch), "outputs": str(scratch)}, "path_map": [],
                   "shm_prefix": PREFIX, "log_level": "warning"})
        assert self.read(60)["type"] == "ready"
        self.req = 0

    def send(self, obj) -> None:
        self.proc.stdin.write(frame(obj))

    def read(self, timeout=20.0):
        import select

        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if select.select([self.proc.stdout], [], [], 0.2)[0]:
                head = self.proc.stdout.read(4)
                if len(head) < 4:
                    return None
                return msgpack.unpackb(self.proc.stdout.read(struct.unpack("<I", head)[0]), raw=False)
        return {"type": "TIMEOUT"}

    def until(self, *types):
        while True:
            m = self.read()
            if m is None or m["type"] in types or m["type"] == "TIMEOUT":
                return m

    def run(self, task, node, inputs):
        spec = self.nodes[node]
        self.send({"type": "execute", "task": task, "job": "j", "node_path": "n", "node_type": f"{self.plugin[0]}@{spec['version']}/{node}",
                   "entry": spec["implementations"][0]["entry"], "inputs": inputs, "want": [o["name"] for o in spec["outputs"]],
                   "preview": {"enabled": False, "max_side": 64, "min_interval_ms": 100}})
        return self.until("result", "failed")

    def request(self, msg, *, expect=("exported", "imported", "req_error")):
        self.req += 1
        self.send({**msg, "req": self.req})
        frames = []
        while True:
            m = self.read()
            frames.append(m)
            if m is None or m["type"] in expect or m["type"] == "TIMEOUT":
                return m, frames


def inline(ty, value):
    return {"ty": ty, "repr": {"repr": "inline", "value": value}}


def verdict(label, reply):
    if reply is None:
        text = "WORKER DIED"
    elif reply["type"] == "req_error":
        e = reply["error"]
        text = f"refused  kind={e['kind']}  {e['message'][:110]!r}"
    else:
        text = f"answered {reply['type']}"
    print(f"{label:<58} {text}", flush=True)


def view(name="x", dtype="F32", shape=(4,), offset=0):
    return {"name": name, "dtype": dtype, "shape": list(shape), "offset": offset}


def main(plugin: Path, scratch: Path) -> None:
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "temp").mkdir(exist_ok=True)
    w = Worker(plugin, scratch)
    done = w.run(1, "TensorSource", {"seed": inline("Int", 3), "side": inline("Int", 64)})
    image = done["outputs"]["image"]["repr"]["id"]
    digest = done["outputs"]["sha256"]["repr"]["value"]
    print(f"worker image resident#{image}, sha256 {digest[:16]}")

    print("\n== valid exports")
    for mode in ("shm", "chunked", "file", "inline"):
        reply, frames = w.request({"type": "export", "value": image, "mode": mode})
        chunks = sum(1 for f in frames if f["type"] == "chunk")
        verdict(f"export {mode}" + (f" ({chunks} chunk frame(s) first)" if chunks else ""), reply)
        if reply["type"] == "exported" and mode == "shm":
            r = reply["desc"]["repr"]
            print(f"    segment {r['segment']} len={r['len']} tensors={r['tensors']} meta={r['meta']}")
            print(f"    exists in the shared-memory folder: {Path('/dev/shm', r['segment']).exists()}")
            w.send({"type": "transfer_done", "segment": r["segment"]})
    reply, _ = w.request({"type": "export", "value": 99999, "mode": "shm"})
    verdict("export of an id the worker does not hold", reply)

    print("\n== hostile imports")
    seg = shared_memory.SharedMemory(name=f"{PREFIX}-{WORKER}-h1", create=True, size=4096, track=False)
    try:
        def shm_import(label, name, length, tensors):
            desc = {"ty": "Image", "repr": {"repr": "shm", "segment": name, "len": length, "tensors": tensors, "meta": {"format": 1, "value": "image"}}}
            reply, _ = w.request({"type": "import", "value": 1 << 63 | 5, "desc": desc})
            verdict(label, reply)

        shm_import("segment name with path characters", "../../etc/passwd", 64, [view("image")])
        shm_import("segment of another worker's prefix", "other-w1-h1", 64, [view("image")])
        shm_import("view larger than the segment", seg.name, 64, [view("image", shape=(1000000,))])
        shm_import("offset past the end", seg.name, 64, [view("image", offset=128)])
        shm_import("misaligned offset", seg.name, 4096, [view("image", offset=3)])
        shm_import("unknown dtype", seg.name, 64, [view("image", dtype="F128")])
        shm_import("negative shape", seg.name, 64, [view("image", shape=(-4,))])
        shm_import("shape product overflowing 64 bits", seg.name, 64, [view("image", shape=(2**40, 2**40))])
        shm_import("repeated tensor names", seg.name, 4096, [view("image"), view("image", offset=64)])
        shm_import("length larger than the real segment", seg.name, 1 << 20, [view("image")])
    finally:
        seg.close()
        seg.unlink()

    def chunk_import(label, chunks, bytes_, tensors):
        for seq, last in chunks:
            w.send({"type": "chunk", "stream": 77, "seq": seq, "last": last, "data": b"\0" * 16})
        desc = {"ty": "Image", "repr": {"repr": "chunked", "stream": 77, "bytes": bytes_, "tensors": tensors, "meta": {"format": 1, "value": "image"}}}
        reply, _ = w.request({"type": "import", "value": 1 << 63 | 6, "desc": desc})
        verdict(label, reply)

    chunk_import("chunks out of order (seq 1 before 0)", [(1, True)], 16, [view("image", shape=(4,))])
    chunk_import("stream shorter than announced", [(0, True)], 64, [view("image", shape=(16,))])
    chunk_import("stream never finished (no last chunk)", [(0, False)], 16, [view("image", shape=(4,))])

    def file_import(label, path):
        desc = {"ty": "Image", "repr": {"repr": "file", "path": str(path), "delete_after": False, "tensors": [view("image")], "meta": {"format": 1, "value": "image"}}}
        reply, _ = w.request({"type": "import", "value": 1 << 63 | 7, "desc": desc})
        verdict(label, reply)

    outside = scratch / "outside.bin"
    outside.write_bytes(b"\0" * 64)
    file_import("bundle file outside the temp folder", outside)
    link = scratch / "temp" / "link.bin"
    link.unlink(missing_ok=True)
    link.symlink_to(outside)
    file_import("symlink inside temp pointing outside", link)
    file_import("path of a system file", "/etc/hostname")

    print("\n== the worker is still healthy")
    tiny = {"ty": "Image", "repr": {"repr": "chunked", "stream": 78, "bytes": 64, "tensors": [view("image", shape=(1, 2, 2, 4))],
            "meta": {"format": 1, "value": "image"}}}
    w.send({"type": "chunk", "stream": 78, "seq": 0, "last": True, "data": bytes(range(64))})
    reply, _ = w.request({"type": "import", "value": 1 << 63 | 8, "desc": tiny})
    verdict("valid chunked import of a 1x2x2x4 float image", reply)
    reply, frames = w.request({"type": "export", "value": 1 << 63 | 8, "mode": "chunked"})
    data = next(f["data"] for f in frames if f["type"] == "chunk")
    print(f"    exported back: {len(data)} bytes, identical to what was sent: {data == bytes(range(64))}")
    w.send({"type": "ping", "nonce": 1})
    print(f"ping -> {w.until('pong')['type']}")
    w.send({"type": "shutdown", "grace_ms": 1000})
    print(f"shutdown -> {w.until('bye')['type']}; leftover segments: {sorted(p.name for p in Path('/dev/shm').glob(PREFIX + '-*'))}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
