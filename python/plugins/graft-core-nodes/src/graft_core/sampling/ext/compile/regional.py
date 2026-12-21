"""Regional torch.compile (X5): compile the repeated blocks of a network, one compiled function per block class.

Modes: `off` (nothing changes, the run is byte-identical to a build without this module) and `blocks`. The worker setting is
`GRAFT_COMPILE` (`off | blocks`; `full` from an older settings file counts as `blocks`, logged once); the `compile` key of a model
descriptor written by the Compile model node wins over the setting.

How it works. `using(module, descriptor)` is entered by the sampler around the model call, after the model is placed. It finds the
repeated blocks (modules of one class that sit together in a ModuleList or Sequential; the outermost such lists only) and gives
each an instance `forward` that calls ONE compiled function per class (`torch.compile(cls.forward)`, the module passed in as an
argument), so the 40 blocks of a DiT compile once, not 40 times. On exit the instance `forward` is removed again: the compiled
module is swapped in only around the model call, nothing else (LoRA merge, offload, text encoders) ever sees a compiled module.
The compile covers a block's `forward` only; forward hooks (the block streamer, LoRA side adapters) stay outside the trace and
keep working, so a streamed model compiles the same way. Rope and norm helpers a block calls are traced with it, and
`components.attention` is trace-safe (sage and flash are custom ops with fake implementations).

Shapes: dynamic shapes are on by default, so a new size or frame count does not recompile every run.

Same seed, same picture. Python state a block reads while it is traced becomes a guard: the quantised linears' route cache,
the device-capability cache and the convrot rotation matrices were filled by the first traced call, so the next call (and the first of the next run)
failed that guard and ran a second graph with other fused kernels. `using()` settles those caches before any trace, so every
run of a worker runs the same graphs. Inductor also rounds fused intermediates to the dtype eager stores them in
(`emulate_precision_casts`), so a compiled step stays within rounding of the eager one instead of drifting over the steps.

Safe fallback: no Triton for a CUDA run, a compile error of any kind (graph break that fails, an operation or quant format that does
not trace, inductor or compiler missing) and a recompile limit all end in the eager forward for that block class, logged once;
errors the eager forward also raises (out of memory included) surface as they would without this module. The compile cost of the
first call and the number of graphs are logged when the model call ends ("no recompiles after model call 2" is the proof).

Inductor's cache lives under `$GRAFT_DATA_DIR/cache/inductor` unless `TORCHINDUCTOR_CACHE_DIR` is set.
"""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Callable

import torch
from graft import is_out_of_memory
from torch import nn

from graft_core.components import attention
from graft_core.components.quant import linear as quant_linear

log = logging.getLogger("graft.compile")

MODES = ("off", "blocks")
ENV = "GRAFT_COMPILE"
RECOMPILE_LIMIT = 64  # per block class: auto-dynamic and a few size classes stay far below it


@dataclass(frozen=True)
class Spec:
    mode: str = "off"
    dynamic: bool = True
    backend: Any = "inductor"  # a name or a callable; the checks pass "eager" / "aot_eager" / a counting backend


_override: list[Spec] = []  # innermost `override()` last
_logged: set[tuple] = set()


def _once(key: tuple, message: str, *args: Any) -> None:
    if key not in _logged:
        _logged.add(key)
        log.info(message, *args)


def normalise(value: Any) -> str:
    name = str(value or "off").strip().lower()
    if name == "full":
        _once(("full",), "compile mode full is not built: using blocks")
        return "blocks"
    if name in MODES:
        return name
    _once(("mode", name), "compile mode %r is not one of %s: using off", name, ", ".join(MODES))
    return "off"


def configured() -> str:
    """The worker setting: `GRAFT_COMPILE`."""
    return normalise(os.environ.get(ENV, "off"))


def choice_for(descriptor: dict[str, Any] | None = None) -> Spec:
    """The spec in force: the innermost `override()`, else the descriptor's `compile` key (a mode name or
    `{"mode": ..., "dynamic": ...}`), else the worker setting."""
    if _override:
        return _override[-1]
    key = (descriptor or {}).get("compile")
    if isinstance(key, dict):
        return Spec(normalise(key.get("mode")), bool(key.get("dynamic", True)))
    if key:
        return Spec(normalise(key))
    return Spec(configured())


@contextlib.contextmanager
def override(mode: str, *, backend: Any = "inductor", dynamic: bool = True) -> Iterator[None]:
    """Force a spec for every `using()` inside (checks, tools)."""
    _override.append(Spec(normalise(mode), dynamic, backend))
    try:
        yield
    finally:
        _override.pop()


# -------------------------------------------------------------------------------------------------------------------- blocks


def _has_params(module: nn.Module) -> bool:
    return any(True for _ in module.parameters(recurse=True))


def blocks_of(module: nn.Module) -> list[nn.Module]:
    """The blocks to compile: in each outermost ModuleList or Sequential, the children whose class occurs at least twice in
    it and that hold parameters, in registration order. Nothing repeated: an empty list (the network stays eager)."""
    out: list[nn.Module] = []
    taken: list[str] = []
    for name, sub in module.named_modules():
        if not isinstance(sub, (nn.ModuleList, nn.Sequential)) or len(sub) < 2:
            continue
        if any(name.startswith(prefix + ".") for prefix in taken):
            continue
        counts: dict[type, int] = {}
        for child in sub:
            counts[type(child)] = counts.get(type(child), 0) + 1
        picked = [c for c in sub if counts[type(c)] >= 2 and _has_params(c)]
        if picked:
            taken.append(name)
            out.extend(picked)
    return out


# ------------------------------------------------------------------------------------------------------------------ compiling

_compiled: dict[tuple, Callable[..., Any]] = {}  # (class, backend, dynamic) -> compiled unbound forward
_failed: set[type] = set()  # classes that fell back to eager (for the life of the worker)


def _configure_dynamo() -> None:
    import torch._dynamo.config as dc

    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(dc, name):
            setattr(dc, name, max(getattr(dc, name), RECOMPILE_LIMIT))
    if hasattr(dc, "accumulated_recompile_limit"):
        dc.accumulated_recompile_limit = max(dc.accumulated_recompile_limit, RECOMPILE_LIMIT * 8)
    import torch._inductor.config as ic

    if hasattr(ic, "emulate_precision_casts"):
        ic.emulate_precision_casts = True
    if "TORCHINDUCTOR_CACHE_DIR" not in os.environ and os.environ.get("GRAFT_DATA_DIR"):
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(os.environ["GRAFT_DATA_DIR"], "cache", "inductor")


def _graphs() -> int:
    from torch._dynamo.utils import counters

    return int(counters["stats"]["unique_graphs"])


def _unsupported(spec: Spec) -> str | None:
    """Why this machine cannot compile with `spec` (None: try)."""
    if spec.backend == "inductor" and torch.cuda.is_available() and importlib.util.find_spec("triton") is None:
        return "Triton is not installed (on Windows install a triton wheel)"
    return None


def idle(module: nn.Module, descriptor: dict[str, Any]) -> str | None:
    """Why `using` compiles nothing although the model's own setting asks for it."""
    spec = choice_for(descriptor)
    if spec.mode == "off" or not descriptor.get("compile"):
        return None
    return _unsupported(spec) or (None if blocks_of(module) else "this model has no repeated blocks to compile")


def _compiled_forward(cls: type, spec: Spec) -> Callable[..., Any]:
    key = (cls, spec.backend if isinstance(spec.backend, str) else id(spec.backend), spec.dynamic)
    fn = _compiled.get(key)
    if fn is None:
        fn = _compiled[key] = torch.compile(cls.forward, backend=spec.backend, dynamic=True if spec.dynamic else None)
    return fn


class _Run:
    """One `using()`: counters for the log line."""

    def __init__(self) -> None:
        self.calls = 0  # model calls (the first block's forwards)
        self.after_two: int | None = None
        self.first_seconds = 0.0
        self.fallbacks = 0


def _wrap(block: nn.Module, spec: Spec, run: _Run, first: bool) -> Callable[..., Any]:
    cls = type(block)
    eager = cls.forward

    def forward(*args: Any, **kwargs: Any) -> Any:
        if first:
            if run.calls == 2:
                run.after_two = _graphs()
            run.calls += 1
        if cls in _failed:
            return eager(block, *args, **kwargs)
        started = time.perf_counter()
        try:
            out = _compiled_forward(cls, spec)(block, *args, **kwargs)
        except Exception as err:  # noqa: BLE001 - any compile-stage failure; a real error is raised again by the eager call
            if is_out_of_memory(err):
                raise
            _failed.add(cls)
            run.fallbacks += 1
            _once(("fail", cls), "compile: %s failed (%s: %s): running it eager", cls.__name__, type(err).__name__, str(err).splitlines()[0][:200] if str(err) else "")
            return eager(block, *args, **kwargs)
        if first and run.calls == 1:
            run.first_seconds = time.perf_counter() - started
        return out

    return forward


@contextlib.contextmanager
def using(module: nn.Module, descriptor: dict[str, Any] | None = None, device: Any = None) -> Iterator[None]:
    """Compile the repeated blocks of `module` while the block runs (see the module docstring). Mode `off`: nothing happens.
    `device` is where the blocks compute (the sampler's device); without it, the current CUDA device if there is one, else the CPU."""
    spec = choice_for(descriptor)
    if spec.mode == "off":
        yield
        return
    why = _unsupported(spec)
    if why is not None:
        _once(("unsupported", why), "compile: %s: running eager", why)
        yield
        return
    blocks = blocks_of(module)
    if not blocks:
        _once(("none", type(module).__name__), "compile: %s has no repeated blocks: running eager", type(module).__name__)
        yield
        return
    _configure_dynamo()
    device = torch.device(device if device is not None else "cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and device.index is None:  # the key a block's input carries: cuda:0, not cuda
        device = torch.device("cuda", torch.cuda.current_device())
    if device.type == "cuda":
        attention.prime(device)
    quant_linear.settle(module, device)  # before any trace: see "Same seed, same picture"
    run = _Run()
    start = _graphs()
    saved = [(b, b.__dict__.get("forward")) for b in blocks]
    for i, b in enumerate(blocks):
        b.__dict__["forward"] = _wrap(b, spec, run, i == 0)
    try:
        yield
    finally:
        for b, old in saved:
            if old is None:
                b.__dict__.pop("forward", None)
            else:
                b.__dict__["forward"] = old
        total = _graphs() - start
        new = 0 if run.after_two is None else _graphs() - run.after_two
        log.info("compile: %d block(s) in %d class(es), %d new graph(s) this run%s%s%s", len(blocks), len({type(b) for b in blocks}), total,
                 f", first model call {run.first_seconds:.1f} s" if run.first_seconds else "",
                 f", {new} recompile(s) after model call 2" if run.after_two is not None and new else "",
                 f", {run.fallbacks} class(es) fell back to eager" if run.fallbacks else "")
