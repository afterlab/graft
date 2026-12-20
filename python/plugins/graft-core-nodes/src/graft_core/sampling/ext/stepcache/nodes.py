"""Step cache node (X3): skip network work on steps whose input barely changed (mechanism: `cache.py`)."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.family import descriptor as d
from graft_core.sampling import extensions
from graft_core.sampling.ext.stepcache import cache

extensions.register_hook(cache.HOOK, cache.factory, title="Step cache")


@g.node(
    id="StepCache",
    version="1.0",
    title="Step cache",
    category="sampling/advanced",
    keywords=["step cache", "teacache", "first block cache", "fbcache", "speed", "faster", "cache"],
    description="Faster sampling by reusing the network's recent work on steps where its input barely changed. fbcache (First "
                "Block Cache) runs the first transformer block every step and skips the rest when that block's change is under "
                "the threshold; teacache skips the whole network call while the estimated change of the network's output (its "
                "input change times the rate measured between computed calls) stays under it and also works for the SD 1.5 and "
                "SDXL UNets; auto picks fbcache for transformer models and teacache otherwise. Higher thresholds skip more and "
                "change the picture more (fbcache about 0.08 to 0.15, teacache on a UNet about 0.1 to 0.2); 0 never skips and "
                "gives the same picture as without this node. The first step, the last step and steps outside start to end percent "
                "(progress 0 to 1) always run: the defaults keep the first 20 % (where the composition forms) and the last 10 % "
                "(fine detail) uncached; max consecutive skips (0: no limit) forces a full step after "
                "that many skips. The log says how many network calls were skipped.",
    type_params={"A": g.arch()},
    inputs=[
        In("model", "Model<A>"),
        In("method", "String", default="auto", choices=list(cache.METHODS)),
        In("threshold", "Float", default=0.1, min=0.0, max=5.0, step=0.01,
           description="A step is skipped while the change stays under this; 0 never skips."),
        In("start_percent", "Float", default=0.2, min=0.0, max=1.0, step=0.01,
           description="No call is skipped before this much progress: the composition forms in the first steps."),
        In("end_percent", "Float", default=0.9, min=0.0, max=1.0, step=0.01,
           description="No call is skipped after this much progress: the last steps refine detail."),
        In("max_consecutive_skips", "Int", default=3, min=0, max=100, advanced=True),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    models=["model"],
)
def step_cache(ctx: g.Context, *, model: g.ModelHandle, method: str, threshold: float, start_percent: float, end_percent: float,
               max_consecutive_skips: int = 3) -> dict:
    if method not in cache.METHODS:
        raise g.UserError(f"method must be one of {list(cache.METHODS)}, got {method!r}")
    if end_percent < start_percent:
        raise g.UserError("end_percent must not be below start_percent")
    params = {"method": method, "threshold": float(threshold), "start_percent": float(start_percent),
              "end_percent": float(end_percent), "max_consecutive_skips": int(max_consecutive_skips)}
    return {"model": d.derive(model, **extensions.with_hook(model.descriptor, cache.HOOK, **params))}
