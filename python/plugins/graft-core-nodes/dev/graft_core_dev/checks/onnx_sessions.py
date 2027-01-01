"""ONNX graphs beside a large model: the manager knows what a session holds on the card, gives it up when a model needs the
room, builds it again for the next run, and leaves graphs on the CPU provider alone."""

from __future__ import annotations

import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

import numpy as np


class _Session:
    alive = 0
    built: list[list] = []
    broken = False  # the CUDA provider's libraries are missing: onnxruntime goes on with the next one

    def __init__(self, path, sess_options=None, providers=None):
        type(self).alive += 1
        self.built.append(providers)
        self._providers = [p if isinstance(p, str) else p[0] for p in providers][1 if self.broken and len(providers) > 1 else 0:]

    def get_providers(self):
        return self._providers

    def __del__(self):
        type(self).alive -= 1

    def get_inputs(self):
        return [types.SimpleNamespace(name="x")]

    def run(self, _outputs, inputs):
        return [inputs["x"] + 1]


def run(family, ctx) -> list[str]:
    if family.NAME != "wan_animate":
        return []
    from graft_worker.models import ModelManager, SimulatedBackend
    from graft_worker.models import backend as B

    from graft_core.components import onnx

    class Card(SimulatedBackend):
        def to_host(self, module):  # what TorchBackend does with a module that is not moved tensor by tensor
            if B._per_tensor(module):
                problems.append("ONNX: the manager would move a session's tensors one by one")
            B._move(module, "cpu")

    fake = types.SimpleNamespace(InferenceSession=_Session, SessionOptions=types.SimpleNamespace,
                                 get_available_providers=lambda: [onnx.CUDA, onnx.CPU])
    problems = []
    with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, onnxruntime=fake):
        folder = Path(tmp, "pose.onnx")
        folder.mkdir()
        Path(folder, "end2end.onnx").write_bytes(b"x" * 1000)
        Path(folder, "tensor").write_bytes(b"x" * 5000)
        if {onnx.nbytes(folder), onnx.nbytes(folder / "end2end.onnx")} != {6000}:
            problems.append("ONNX: the tensor files beside a graph are not counted")
        x = np.zeros(2)
        for provider, held in ((onnx.CUDA, 6000), (onnx.CPU, 0)):
            manager = ModelManager(backend=Card(10_000))
            entry = manager.get(provider, load=lambda p=provider: onnx.OnnxModel(folder, p), bytes_hint=onnx.nbytes(folder), offload=onnx.WHOLE)
            with manager.use(entry, device=onnx.use_device(provider)):
                if float(entry.module.run(x)[0][0]) != 1:
                    problems.append("ONNX: a single array is not the graph's first input")
            if manager.backend.free(manager._gpu_used()) != 10_000 - held:
                problems.append(f"ONNX on {provider}: the manager counts {manager._gpu_used()} bytes on the card, not {held}")
            manager.trim(9_000)
            if _Session.alive != (0 if held else 1) or manager._gpu_used():
                problems.append(f"ONNX on {provider}: {_Session.alive} session(s) left after the card was asked for")
            with manager.use(entry, device=onnx.use_device(provider)):
                entry.module.run(x)
            manager.unload_all()
            del entry
        with mock.patch.object(_Session, "broken", True), mock.patch.object(onnx.log, "warning") as said:
            graph = onnx.OnnxModel(folder, onnx.CUDA)
            graph.run(x)
            graph.run(x)
            if said.call_count != 1 or graph.provider != onnx.CPU:
                problems.append("ONNX: a graph that fell back to the CPU does not say so once")
            del graph
        if _Session.alive:
            problems.append("ONNX: a session outlives its entry")
    return problems
