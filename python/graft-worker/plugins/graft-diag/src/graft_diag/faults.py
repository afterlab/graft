"""Diagnostic nodes for two host-side paths that need no GPU: side effects and out-of-memory recovery.

`EffectWrite` is a side-effect node: the host sends `Execute.effect` (`approved`, `idempotency_key`) and the node
does its effect at most once per key. `FakeMemoryModelLoad` -> `FakeMemoryModelUse` simulate a model that does not
fit the card in some memory modes, so the host's out-of-memory handling (one retry in auto mode, then a fix that sets
the loader's `memory_mode`) can be shown on the CPU.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import graft as lx
from graft import In, Out
from graft_diag.nodes import LOADER, _fake_descriptor, _load_fake

MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
LEDGER_DIR = "effects"


def _ledger_folder(ctx: lx.Context) -> Path:
    sink = ctx.sink()
    base = Path(sink["output_dir"]) if sink else ctx.temp_path(".d").parent
    return base / LEDGER_DIR


@lx.node(
    id="EffectWrite", title="Effect write",
    category="diagnostics/probes", cache="none",
    effect={"kind": "diag.write", "requires_approval": True},
    description="A side-effect node that writes a small text file named after its idempotency key (under the sink's "
                "output folder, or the worker's temp folder). It refuses to run when the host did not approve the "
                "effect, and a second run with the same key does nothing and reports performed = false.",
    inputs=[In("text", "String", default="hello")],
    outputs=[Out("idempotency_key", "String"), Out("approved", "Bool"), Out("performed", "Bool"), Out("file", "String")],
    device="cpu",
)
def effect_write(ctx: lx.Context, *, text):
    effect = ctx.effect
    if effect is None:
        raise lx.UserError("EffectWrite is a side-effect node; the host sent no effect context")
    if not effect.approved:
        raise lx.UserError("the effect was not approved; EffectWrite did nothing")
    if not effect.idempotency_key:
        raise lx.UserError("the host sent an empty idempotency key")
    # The key is the host's text; only a hash of it becomes a file name.
    name = hashlib.sha256(effect.idempotency_key.encode("utf-8")).hexdigest()[:32] + ".txt"
    folder = _ledger_folder(ctx)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    performed = False
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # exclusive: the ledger entry is the lock
    except FileExistsError:
        ctx.log.info("effect %s already done; skipped", effect.idempotency_key)
    else:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        performed = True
        ctx.log.info("effect %s done", effect.idempotency_key)
    return {"idempotency_key": effect.idempotency_key, "approved": effect.approved, "performed": performed, "file": name}


@lx.node(
    id="FakeMemoryModelLoad", title="Fake memory model load",
    category="diagnostics/models", description="Register a fake model of a given size and carry the chosen memory mode in its descriptor. "
                "FakeMemoryModelUse reads it, so a fix that sets `memory_mode` here changes whether the use succeeds.",
    inputs=[
        In("name", "String", default="fake-big-model"),
        In("size_mb", "Int", default=1536, min=1, max=1000000),
        In("memory_mode", "String", default="gpu", choices=MEMORY_MODES),
    ],
    outputs=[Out("model", "Model<diag>")], device="cpu", models=[],
)
def fake_memory_model_load(ctx: lx.Context, *, name, size_mb, memory_mode):
    descriptor = {**_fake_descriptor(name, size_mb), "memory_mode": memory_mode}
    ctx.models.get(descriptor["key"], load=lambda: _load_fake(descriptor), bytes_hint=descriptor["bytes"], label=name, arch="diag")
    return {"model": lx.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch="diag")}


# Share of the model that has to be on the card at once, per memory mode (the rest is offloaded).
_RESIDENT_SHARE = {"gpu": 1.0, "model_offload": 0.5, "sequential_offload": 0.125}


def _effective_mode(mode: str, oom_retry: bool) -> str:
    if mode == "auto":  # gpu first, sequential offload on the host's retry (as the model manager does)
        return "sequential_offload" if oom_retry else "gpu"
    return mode


@lx.node(
    id="FakeMemoryModelUse", title="Fake memory model use",
    category="diagnostics/models", description="Pretend to run a model on a card of card_mb MiB. In the loader's memory mode the model needs a share "
                "of its size on the card; when that does not fit it raises an out-of-memory error, as a real node would.",
    inputs=[In("model", "Model<diag>"), In("card_mb", "Int", default=1024, min=1, max=1000000)],
    outputs=[Out("report", "String")], device="cpu", models=["model"],
)
def fake_memory_model_use(ctx: lx.Context, *, model, card_mb):
    descriptor = model.descriptor
    if descriptor.get("loader") != LOADER:
        raise lx.UserError("this node needs a model made by FakeMemoryModelLoad")
    mode = descriptor.get("memory_mode", "gpu")
    effective = _effective_mode(mode, ctx.oom_retry)
    size_mb = descriptor["bytes"] // (1024 * 1024)
    need_mb = int(size_mb * _RESIDENT_SHARE[effective])
    ctx.progress(1, 2, "encode", f"{need_mb} MiB needed on a {card_mb} MiB card ({effective})")
    if need_mb > card_mb:
        raise MemoryError(
            f"simulated out of memory: {descriptor['name']} needs {need_mb} MiB on the card in memory mode "
            f"{mode}{' (auto tried ' + effective + ')' if effective != mode else ''}, the card has {card_mb} MiB"
        )
    ctx.progress(2, 2, "encode")
    return {"report": f"{descriptor['name']} fits: {need_mb} of {card_mb} MiB in {effective}"}
