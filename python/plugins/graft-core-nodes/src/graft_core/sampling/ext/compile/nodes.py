"""Compile model (X5): choose torch.compile for one model."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.family import descriptor as d
from graft_core.sampling import settings
from graft_core.sampling.ext.compile.regional import MODES


@g.node(
    id="CompileModel",
    version="1.0",
    title="Compile model",
    category="sampling/advanced",
    keywords=["compile", "torch.compile", "inductor", "triton", "speed", "regional"],
    description="Compile the repeated blocks of this model with torch.compile for faster steps: blocks compiles one function per "
                "block class and reuses it, off leaves the model alone. The first run pays the compile time (cached on disk "
                "afterwards); a block that does not compile, or a machine without Triton, runs eager and says so in the log. "
                "Pictures can differ slightly from uncompiled ones at the same seed: each step rounds a little differently, and "
                "few-step (turbo) models turn that into visible changes in small and background details. Compiled runs repeat exactly. "
                "Wins over the worker setting. Changes the descriptor only; the weights stay shared.",
    type_params={"A": g.arch()},
    inputs=[
        In("model", "Model<A>"),
        In("mode", "String", default="blocks", choices=list(MODES)),
        In("dynamic", "Bool", default=True, advanced=True,
           description="Compile for any size and frame count, so a new size does not recompile."),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    models=["model"],
)
def compile_model(ctx: g.Context, *, model: g.ModelHandle, mode: str, dynamic: bool = True) -> dict:
    if mode not in MODES:
        raise g.UserError(f"mode must be one of {list(MODES)}, got {mode!r}")
    spec = {"mode": mode, "dynamic": bool(dynamic)}
    descriptor = {**model.descriptor, "compile": spec}
    return {"model": d.handle(descriptor if mode == "off" else settings.note(descriptor, "compile", "Compile model", spec))}
