"""Protocol robustness probe: malformed and out-of-order input must never kill the worker, and the
worker must leave when stdin closes or on shutdown. Prints what the worker answered.

    python examples/protocol_probe.py <plugin dir>   # a plugin with a built manifest, e.g. the diagnostic plugin
"""

import json
import struct
import subprocess
import sys
import time
from pathlib import Path

import msgpack


def frame(obj) -> bytes:
    body = msgpack.packb(obj, use_bin_type=True)
    return struct.pack("<I", len(body)) + body


def read(proc, timeout=10.0):
    import select

    end = time.monotonic() + timeout
    buf = proc.stdout
    while time.monotonic() < end:
        if select.select([buf], [], [], 0.2)[0]:
            head = buf.read(4)
            if len(head) < 4:
                return None
            return msgpack.unpackb(buf.read(struct.unpack("<I", head)[0]), raw=False)
    return "TIMEOUT"


def show(label, msg):
    kinds = msg.get("type") if isinstance(msg, dict) else msg
    extra = ""
    if isinstance(msg, dict) and msg.get("type") in ("failed", "init_failed", "req_error"):
        e = msg["error"]
        extra = f" kind={e['kind']} message={e['message']!r}"
    print(f"{label:<44} -> {kinds}{extra}", flush=True)


def spawn():
    proc = subprocess.Popen([sys.executable, "-I", "-X", "utf8", "-m", "leaxer_worker"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    hello = read(proc, 60)
    show("(start)", hello)
    return proc


def execute(task, entry, inputs=None):
    return {"type": "execute", "task": task, "job": "j", "node_path": "n", "node_type": "x", "entry": entry,
            "inputs": inputs or {}, "want": [], "preview": {"enabled": False, "max_side": 64, "min_interval_ms": 100}}


def main(plugin: Path) -> None:
    manifest = json.loads((plugin / "leaxer-plugin.json").read_text())
    sleep_entry = next(n["implementations"][0]["entry"] for n in manifest["nodes"] if n["id"] == "Sleep")
    init = {"type": "init", "worker_id": "w", "env_id": "e", "plugins": [{"name": manifest["name"], "version": manifest["version"],
            "root": str(plugin.resolve()), "manifest_hash": manifest["manifest_hash"]}],
            "settings": {"device_index": 0, "memory_mode": "auto", "attention": "sdpa", "deterministic": False, "preview_method": "none"},
            "dirs": {"temp": "/tmp/lx-probe", "cache": "/tmp/lx-probe", "outputs": "/tmp/lx-probe"}, "path_map": [],
            "shm_prefix": "p", "log_level": "info"}

    print("== malformed and out-of-order input")
    proc = spawn()
    proc.stdin.write(frame({"type": "execute", "task": 1}))  # execute with missing fields
    proc.stdin.write(frame({"type": "from_the_future", "x": 1}))  # unknown message type
    proc.stdin.write(frame({"no_type_at_all": True}))
    proc.stdin.write(frame(execute(2, sleep_entry)))  # execute before init
    proc.stdin.write(frame({"type": "ping", "nonce": 7}))
    for label in ("execute with missing fields", "ping (frames before it were skipped)", "execute before init"):
        show(label, read(proc))
    proc.stdin.write(frame(init))
    show("after init", read(proc))
    proc.stdin.write(frame(execute(3, "no.such:entry")))
    for label in ("execute of an unknown entry", "(model_state)"):
        show(label, read(proc))
    proc.stdin.write(frame(execute(4, sleep_entry, {"seconds": {"ty": "Float", "repr": {"repr": "inline", "value": "soon"}}, "steps": {"ty": "Int", "repr": {"repr": "inline", "value": 2}}})))
    for label in ("execute with a bad value", "(its failure)"):
        show(label, read(proc))
    proc.stdin.write(frame({"type": "ping", "nonce": 8}))
    show("ping after all that", read(proc))
    proc.stdin.close()
    t = time.monotonic()
    print(f"stdin closed: worker exit code {proc.wait(10)} after {time.monotonic() - t:.2f}s")

    print("== shutdown while a task runs")
    proc = spawn()
    proc.stdin.write(frame(init))
    show("init", read(proc))
    proc.stdin.write(frame(execute(1, sleep_entry, {"seconds": {"ty": "Float", "repr": {"repr": "inline", "value": 30.0}}, "steps": {"ty": "Int", "repr": {"repr": "inline", "value": 300}}})))
    time.sleep(0.5)
    proc.stdin.write(frame({"type": "shutdown", "grace_ms": 2000}))
    seen = []
    while True:
        m = read(proc)
        if m in (None, "TIMEOUT"):
            break
        seen.append(m["type"])
    print("frames after shutdown:", [s for s in seen if s != "progress"], f"(+{seen.count('progress')} progress)")
    print("exit code", proc.wait(10))

    print("== stdin closes while a node ignores cancel")
    hang_entry = next(n["implementations"][0]["entry"] for n in manifest["nodes"] if n["id"] == "Hang")
    proc = spawn()
    proc.stdin.write(frame(init))
    show("init", read(proc))
    proc.stdin.write(frame(execute(1, hang_entry, {"seconds": {"ty": "Float", "repr": {"repr": "inline", "value": 600.0}}})))
    show("execute (hangs)", read(proc))
    time.sleep(0.3)
    proc.stdin.close()
    t = time.monotonic()
    print(f"stdin closed: worker exit code {proc.wait(15)} after {time.monotonic() - t:.2f}s (grace 2s, then it leaves on its own)")


main(Path(sys.argv[1]))
