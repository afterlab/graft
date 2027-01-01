"""ONNX graphs as model-manager entries. A graph holds no code; onnxruntime runs it on the CPU or, when its CUDA provider is
installed, on the GPU. A session cannot move between devices, so the entry's `to()` gives it up instead: the manager then
counts the graph's weights as accelerator memory while it runs and gets them back when another model needs the room (the
next run builds the session again).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("graft.onnx")

CPU, CUDA = "CPUExecutionProvider", "CUDAExecutionProvider"
# How a graph names a file its tensors are in (TensorProto.external_data): the pair "location", <length><file name>.
_LOCATION = re.compile(rb"\x0a\x08location\x12([\x01-\x7f])", re.DOTALL)
WHOLE = "whole"  # the manager's policy for a session: placed at once, never streamed block by block


def provider_for(choice: str) -> str:
    """`auto`: CUDA when onnxruntime offers it, else the CPU; `gpu` requires it; `cpu` is always there."""
    import onnxruntime as ort

    have = CUDA in ort.get_available_providers()
    if choice == "cpu" or (choice == "auto" and not have):
        return CPU
    if not have:
        raise ValueError("device is gpu but onnxruntime has no CUDA provider (the CPU build is installed); use auto or cpu")
    return CUDA


def use_device(provider: str) -> str | None:
    """The `device` of `ctx.models.use` for sessions of `provider`: the CPU provider takes no accelerator memory."""
    return "cpu" if provider == CPU else None


def graph_file(path: Path) -> Path:
    """The graph of an `.onnx` file, or of a folder that keeps its tensors in files beside `end2end.onnx`."""
    path = Path(path)
    if path.is_dir():
        path = path / "end2end.onnx"
    if path.suffix.lower() != ".onnx":
        raise ValueError(f"{path.name} is not an .onnx file")
    return path


def nbytes(path: Path) -> int:
    """The weights of a graph: its file, with the tensor files beside it, which are all files of a `*.onnx` folder of its own or else those
    the graph names."""
    path = graph_file(path)
    files = set(path.parent.iterdir()) if path.parent.suffix.lower() == ".onnx" else {path, *_tensor_files(path)}
    return sum(f.stat().st_size for f in files if f.is_file())


def _tensor_files(graph: Path) -> set[Path]:
    """The files a graph keeps its tensors in. Such a graph is small: a large one holds them itself and is not read for this."""
    if graph.stat().st_size > 64 << 20:
        return set()
    data = graph.read_bytes()
    names = (data[m.end():m.end() + m.group(1)[0]] for m in _LOCATION.finditer(data))
    return {graph.parent / name.decode("utf-8", "replace") for name in names}


class OnnxModel:
    """One graph on one provider; the session is built on first use and after the manager took it off the accelerator."""

    def __init__(self, path: Path, provider: str):
        self.path, self.provider = graph_file(path), provider
        self._session: Any = None

    @property
    def session(self) -> Any:
        if self._session is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            # as much memory as the graph asks for: the default grows in powers of two and keeps the surplus
            providers = [CPU] if self.provider == CPU else [(self.provider, {"arena_extend_strategy": "kSameAsRequested"}), CPU]
            self._session = ort.InferenceSession(str(self.path), sess_options=opts, providers=providers)
            # Its libraries not found, onnxruntime takes the next provider and says nothing that a user sees.
            if self.provider not in self._session.get_providers():
                log.warning("%s runs on the processor, which is slower: onnxruntime %s cannot use the graphics card with this PyTorch build",
                            self.path.name, getattr(ort, "__version__", ""))
                self.provider = CPU
        return self._session

    def to(self, device: Any) -> OnnxModel:
        if self.provider != CPU and str(device) == "cpu":
            self._session = None  # onnxruntime frees its memory with the session
        return self

    def run(self, inputs: np.ndarray | dict[str, np.ndarray]) -> list[np.ndarray]:
        """Every output; a single array goes to the graph's first input."""
        if not isinstance(inputs, dict):
            inputs = {self.session.get_inputs()[0].name: inputs}
        return self.session.run(None, inputs)
