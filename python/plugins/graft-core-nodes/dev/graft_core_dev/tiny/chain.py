"""Run a chain of nodes through the worker's code path and assert on the outputs (docs/porting-a-model.md, "Checks").

A chain is the `run_node --chain` format: `[{"id", "node", "inputs"}]`, an input `{"$from": "<step>.<port>"}` takes an
earlier output, a model file is `{"path", "name", "kind", "arch"}`; in-process an input may also be a value descriptor
(`NodeHost.resident(value, type)`: a model handle, conditioning or image made by the caller). `run` executes it in-process (the worker's plugin
loading, executor, value store and model manager; `tools.node_harness`) and returns every output with a content
hash, so two runs can be compared bit for bit; `run_protocol` runs the same chain once through
`python -m graft_worker.run_node` (a real worker process speaking the protocol).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import graft as g
import torch


@dataclass
class Output:
    value: Any
    hash: str
    shape: tuple[int, ...] | None = None
    finite: bool = True


@dataclass
class ChainRun:
    outputs: dict[str, Output] = field(default_factory=dict)  # "<step>.<port>" -> output
    logs: list[str] = field(default_factory=list)

    def hashes(self) -> dict[str, str]:
        return {k: v.hash for k, v in self.outputs.items()}


def _tensors(value: Any) -> list[tuple[str, torch.Tensor]]:
    if isinstance(value, torch.Tensor):
        return [("", value)]
    if isinstance(value, (g.ImageValue, g.MaskValue)):
        return [("", value.tensor)]
    if isinstance(value, g.LatentValue):
        out = [("samples", value.samples)]
        out += [(f"part.{k}", v) for k, v in sorted((getattr(value, "parts", None) or {}).items())]
        return out + ([("noise_mask", value.noise_mask)] if value.noise_mask is not None else [])
    if isinstance(value, getattr(g, "AudioValue", ())):
        return [("waveform", value.waveform)]
    if isinstance(value, getattr(g, "VideoValue", ())):
        out = [("frames", value.frames)] if value.frames is not None else []
        return out + ([("audio", value.audio.waveform)] if value.audio is not None else [])
    if isinstance(value, g.ConditioningValue):
        out = []
        for i, e in enumerate(value.entries):
            out.append((f"{i}.cross_attn", e.cross_attn))
            if e.pooled is not None:
                out.append((f"{i}.pooled", e.pooled))
        return out
    return []


def _files_by_content(value: Any) -> Any:
    """A file a node made as its mime, meta and bytes: its path is a new temporary one every run."""
    if isinstance(value, g.FileValue) or type(value).__name__ == "ValueReprFile":  # made in-process, or as the worker hands it on
        path = Path(value.path)
        data = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        return {"mime": getattr(value, "mime", None), "meta": value.meta, "sha256": data}
    if isinstance(value, (list, tuple)):
        return [_files_by_content(v) for v in value]
    return value


def content_hash(value: Any) -> str:
    """sha256 over the value's tensors (dtype, shape and bytes), else over its JSON form (files by their bytes); model handles hash
    their key."""
    h = hashlib.sha256()
    tensors = _tensors(value)
    if tensors:
        for name, t in tensors:
            t = t.detach().cpu().contiguous()
            h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
            h.update((t.view(torch.uint8) if t.dtype.itemsize == 1 else t.float()).numpy().tobytes())
    elif isinstance(value, g.ModelHandle):
        h.update(value.key.encode())
    else:
        h.update(json.dumps(_files_by_content(value), sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def _finite(value: Any) -> bool:
    return all(bool(torch.isfinite(t.float()).all()) for _, t in _tensors(value) if t.is_floating_point())


# The packs loaded beside a pack's own, by its folder: a harness whose chains use another pack's nodes names them (`WITH`),
# and every host made for that pack afterwards (check_family's and the cross-family checks') has them.
BESIDE: dict[Path, tuple[Path, ...]] = {}


def host_for(plugin_dir: Path):
    from graft_core_dev.tools.node_harness import NodeHost

    host = NodeHost(Path(plugin_dir))
    for other in BESIDE.get(Path(plugin_dir).resolve(), ()):
        _load_beside(host, other)
    return host


def _load_beside(host: Any, plugin_dir: Path) -> None:
    """Load a second pack into a `NodeHost`, as the worker does, from what its code declares now (other harnesses or tests in
    this process may have added declarations, so the manifest's hash need not match)."""
    import graft.manifest
    from graft_worker import _protocol as p

    built = graft.manifest.collect(plugin_dir)
    host.plugins.load(p.PluginLoad(name=built["name"], version=built["version"], root=str(plugin_dir), manifest_hash=built["manifest_hash"]))


def run(host: Any, steps: list[dict[str, Any]]) -> ChainRun:
    """Execute `steps` on a `NodeHost` (one task per step); raises with the worker's error when a step fails."""
    from graft_worker import _protocol as p
    from graft_worker.run_node import build_input

    descs: dict[str, Any] = {}
    out = ChainRun()
    for step in steps:
        node = host.nodes[step["node"]]
        ports = {pt["name"]: pt for pt in node.spec["inputs"]}
        type_vars = {tp["name"] for tp in node.spec["type_params"]}
        inputs = {k: v if isinstance(v, p.ValueDesc) else build_input(ports[k], v, descs, type_vars)
                  for k, v in step.get("inputs", {}).items()}
        host._task += 1
        execute = p.Execute(task=host._task, job="chain", node_path=step["id"], node_type=node.node_type, entry=node.entry, inputs=inputs,
                            want=[o["name"] for o in node.spec["outputs"]],
                            preview=p.PreviewSpec(enabled=False, max_side=64, min_interval_ms=0))
        host._sent.clear()
        host._capture.lines.clear()
        host.executor.run(execute, threading.Event())
        end = host._sent[-1]
        if not isinstance(end, p.WorkerResult):
            raise RuntimeError(f"step {step['id']} ({step['node']}) failed: {end}")
        out.logs += host._capture.lines
        for port, desc in end.outputs.items():
            key = f"{step['id']}.{port}"
            descs[key] = desc
            value = host.value(desc)
            tensors = _tensors(value)
            out.outputs[key] = Output(value=value, hash=content_hash(value), shape=tuple(tensors[0][1].shape) if tensors else None,
                                      finite=_finite(value))
    return out


def check(run_a: ChainRun, *, run_b: ChainRun | None = None, shapes: dict[str, tuple[int, ...]] | None = None) -> list[str]:
    """Problems: non-finite outputs, shapes other than expected, and (with `run_b`, the same chain and seed) any
    output whose hash differs."""
    problems = [f"{k}: not finite" for k, o in run_a.outputs.items() if not o.finite]
    for key, want in (shapes or {}).items():
        got = run_a.outputs.get(key)
        if got is None or tuple(got.shape or ()) != tuple(want):
            problems.append(f"{key}: shape {None if got is None else got.shape}, expected {tuple(want)}")
    if run_b is not None:
        for key, o in run_a.outputs.items():
            other = run_b.outputs.get(key)
            if other is None or other.hash != o.hash:
                problems.append(f"{key}: same seed, different output ({o.hash} vs {None if other is None else other.hash})")
    return problems


def same(run_a: ChainRun, key_a: str, run_b: ChainRun, key_b: str) -> bool:
    return run_a.outputs[key_a].hash == run_b.outputs[key_b].hash


def run_protocol(plugin_dir: Path, steps: list[dict[str, Any]], out: Path | None = None, *, more: tuple[Path, ...] = ()) -> tuple[int, Path]:
    """The chain through `python -m graft_worker.run_node` (a worker process), with the plugins `more` loaded beside
    `plugin_dir`; returns its exit status and output folder. The worker reads PYTHONPATH (`--pythonpath`): a checkout has
    `graft_worker` on it, not installed."""
    out = out or Path(tempfile.mkdtemp(prefix="graft-chain-"))
    out.mkdir(parents=True, exist_ok=True)
    chain = out / "chain.json"
    chain.write_text(json.dumps(steps, indent=2), encoding="utf-8")
    proc = subprocess.run([sys.executable, "-m", "graft_worker.run_node", str(plugin_dir), "--chain", str(chain), "--out", str(out), "--pythonpath",
                           *(a for d in more for a in ("--with", str(d)))],
                          capture_output=True, text=True)
    (out / "transcript.txt").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    return proc.returncode, out


__all__ = ["ChainRun", "Output", "check", "content_hash", "host_for", "run", "run_protocol", "same"]
