"""Model Attention (X4): choose the attention backend of one model."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.components.attention import USER_CHOICES
from graft_core.family import descriptor as d
from graft_core.sampling import settings


@g.node(
    id="ModelAttention",
    version="1.0",
    title="Model attention",
    category="sampling/advanced",
    keywords=["attention", "sage", "sageattention", "flash", "flash-attn", "sdpa", "backend", "speed"],
    description="Choose the attention backend for this model: auto (SageAttention when installed and the call suits it, else "
                "PyTorch sdpa), sdpa, sage or flash. A call the backend cannot take (mask, fp32, head size, CPU) runs on sdpa. "
                "Wins over the worker setting. Changes the descriptor only; the weights stay shared.",
    type_params={"A": g.arch()},
    inputs=[In("model", "Model<A>"), In("backend", "String", default="auto", choices=list(USER_CHOICES))],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    models=["model"],
)
def model_attention(ctx: g.Context, *, model: g.ModelHandle, backend: str) -> dict:
    if backend not in USER_CHOICES:
        raise g.UserError(f"backend must be one of {list(USER_CHOICES)}, got {backend!r}")
    descriptor = {**model.descriptor, "attention": backend}
    return {"model": d.handle(descriptor if backend == "auto" else settings.note(descriptor, "attention", "Model attention", backend))}
