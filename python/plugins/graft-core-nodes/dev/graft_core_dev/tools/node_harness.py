"""In-process node host for the gate tools: the worker's own plugin loading, executor, value store, model
manager and task context, driven directly (no child process, no frames).

Inputs that only nodes of later packages could produce (a loaded model, conditioning, a latent) are put
into the value store as resident values, the way an earlier node's outputs arrive in a worker. From there
on everything is the worker's code path: the manifest hash check at plugin load, input decoding and
defaults, `torch.inference_mode()`, progress, throttled previews through the plugin's
`preview_matrices.json`, and output encoding into resident values. `python -m graft_worker.run_node`
is the same path over the protocol; it is the tool once loaders and encoders exist as nodes.
"""

from __future__ import annotations

import json
import logging
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import graft as g
import torch
from graft_worker import _protocol as p
from graft_worker.executor import Executor
from graft_worker.models import ModelManager
from graft_worker.plugins import PluginSet
from graft_worker.values import ValueStore

WORKER_ID = "w-gate"
SCALARS = {"Int", "Float", "String", "Bool", "Seed"}


@dataclass
class NodeRun:
    outputs: dict[str, Any]
    previews: list[tuple[int, int, bytes]] = field(default_factory=list)
    progress: list[tuple[int, int]] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    ms: int = 0
    peak_vram_bytes: int | None = None


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(f"{record.name}: {record.getMessage()}")


class NodeHost:
    def __init__(self, plugin_root: Path, *, device_index: int = 0, memory_mode: str = "auto", preview_side: int = 256,
                 vram_budget_bytes: int | None = None):
        root = Path(plugin_root).resolve()
        manifest = json.loads((root / "graft-plugin.json").read_text(encoding="utf-8"))
        self.plugins = PluginSet()
        self.plugins.load(p.PluginLoad(name=manifest["name"], version=manifest["version"], root=str(root),
                                       manifest_hash=manifest["manifest_hash"]))
        self.store = ValueStore()
        self.store.worker_id = WORKER_ID
        if torch.cuda.is_available():
            torch.zeros(1, device=f"cuda:{device_index}")  # the executor resets CUDA's peak statistics before a node runs, which needs a live context
        self.models = ModelManager(torch, device_index, vram_budget_bytes=vram_budget_bytes)
        scratch = Path(tempfile.mkdtemp(prefix="graft-gate-"))
        settings = p.WorkerSettings(device_index=device_index, memory_mode=memory_mode, attention="sdpa", deterministic=False,
                                    preview_method="latent_rgb")
        dirs = p.WorkerDirs(temp=str(scratch / "temp"), cache=str(scratch / "cache"), outputs=str(scratch / "outputs"))
        self._sent: list[Any] = []
        self.executor = Executor(worker_id=WORKER_ID, send=self._sent.append, plugins=self.plugins, store=self.store,
                                 models=self.models, settings=settings, dirs=dirs, torch=torch)
        self.preview_side = preview_side
        self._task = 0
        self._capture = _Capture()
        for name in ("graft.node", "graft.models"):
            logger = logging.getLogger(name)
            logger.setLevel(logging.INFO)
            logger.addHandler(self._capture)

    @property
    def nodes(self) -> dict[str, Any]:
        """The nodes of the loaded packs: each id is its newest major, and `Id@1` one of them."""
        served = sorted(self.plugins.by_entry.values(), key=lambda n: tuple(int(v) for v in n.spec["version"].split(".")))
        return {n.spec["id"]: n for n in served} | {f"{n.spec['id']}@{n.spec['version'].split('.')[0]}": n for n in served}

    def resident(self, value: Any, ty: str) -> p.ValueDesc:
        """Place a value in the worker's store, as an earlier node's output would be."""
        vid = self.store.put(value, ty)
        descriptor = value.descriptor if isinstance(value, g.ModelHandle) else None
        return p.ValueDesc(ty=ty, repr=p.ValueReprResident(id=vid, worker=WORKER_ID, descriptor=descriptor))

    def model(self, descriptor: dict[str, Any], *, load, label: str) -> g.ModelHandle:
        """Register a loaded module with the model manager under the descriptor's key and return its handle."""
        self.models.get(descriptor["key"], load=load, label=label, arch=descriptor["arch"])
        return g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=descriptor["arch"])

    def run(self, node_id: str, inputs: dict[str, Any], *, previews: bool = False, preview_ms: int = 0,
            sink: p.SinkCtx | None = None) -> NodeRun:
        """Run one node. `inputs` maps ports to a `ValueDesc`, a `(value, type)` pair placed as resident,
        or a scalar; `sink` is the output sink the engine hands an output node. Raises with the worker's error
        on failure."""
        node = self.nodes[node_id]
        ports = {port["name"]: port for port in node.spec["inputs"]}
        descs = {}
        for name, value in inputs.items():
            if isinstance(value, p.ValueDesc):
                descs[name] = value
            elif isinstance(value, tuple):
                descs[name] = self.resident(*value)
            elif isinstance(value, list) and value and isinstance(value[0], tuple):  # a variadic port: one item per instance
                descs[name] = p.ValueDesc(ty=f"List<{value[0][1]}>", repr=p.ValueReprList(items=[self.resident(*v) for v in value]))
            else:
                ty = ports[name]["ty"]
                descs[name] = p.ValueDesc(ty=ty if ty in SCALARS else "Any", repr=p.ValueReprInline(value=value))
        self._task += 1
        execute = p.Execute(task=self._task, job="gate", node_path=node_id, node_type=node.node_type, entry=node.entry,
                            inputs=descs, want=[o["name"] for o in node.spec["outputs"]],
                            preview=p.PreviewSpec(enabled=previews, max_side=self.preview_side, min_interval_ms=preview_ms), sink=sink)
        self._sent.clear()
        self._capture.lines.clear()
        self.executor.run(execute, threading.Event())
        end = self._sent[-1]
        if not isinstance(end, p.WorkerResult):
            raise RuntimeError(f"{node_id} did not finish: {end}")
        return NodeRun(
            outputs={k: self.value(d) for k, d in end.outputs.items()},
            previews=[(m.width, m.height, m.rgb) for m in self._sent if isinstance(m, p.Preview)],
            progress=[(m.step, m.total) for m in self._sent if isinstance(m, p.Progress)],
            logs=list(self._capture.lines),
            ms=end.stats.ms,
            peak_vram_bytes=end.stats.peak_vram_bytes,
        )

    def value(self, desc: p.ValueDesc) -> Any:
        r = desc.repr
        return self.store.get(r.id) if isinstance(r, p.ValueReprResident) else getattr(r, "value", r)

    def set_vram_budget(self, nbytes: int | None) -> None:
        """Emulate a smaller card: the manager plans for `nbytes` and, with a budget, torch refuses to allocate past it."""
        self.models.backend._budget = nbytes  # TorchBackend's budget: capacity and free memory follow it
        if torch.cuda.is_available():
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, nbytes / total) if nbytes else 1.0)

    def release(self) -> None:
        self.store.clear()
