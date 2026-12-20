"""Beyond-native resolution nodes (HR): DyPE (rotary DiTs), Deep shrink and HyperTile (SD UNets). Each returns the model
with a sampler hook; the settings that change nothing return the model as it is."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.family import descriptor as d
from graft_core.family import find_family
from graft_core.sampling import extensions
from graft_core.sampling.ext.hires import dype, unet

CATEGORY = "sampling/resolution"
_MODEL = {"type_params": {"A": g.arch()}, "outputs": [Out("model", "Model<A>")], "device": "cpu", "models": ["model"]}


def _without(model: g.ModelHandle, hook: str) -> g.ModelHandle:
    kept = [h for h in (model.descriptor.get(extensions.HOOKS_KEY) or []) if h.get("id") != hook]
    if not kept and extensions.HOOKS_KEY not in model.descriptor:
        return model
    return d.derive(model, **{extensions.HOOKS_KEY: kept})


def _hooked(model: g.ModelHandle, hook: str, **params) -> dict:
    return {"model": d.derive(model, **extensions.with_hook(model.descriptor, hook, **params))}


def _kind(model: g.ModelHandle) -> str | None:
    family = find_family(model.arch)
    return None if family is None else family.sampling(model.arch).kind


@g.node(
    id="DyPE", version="1.0", title="DyPE (beyond-native resolution)", category=CATEGORY,
    keywords=["DyPE", "high resolution", "4K", "2048", "position extrapolation", "YaRN", "NTK", "upscale", "beyond native"],
    description="Render a rotary DiT (FLUX.1, FLUX.2, Krea 2, Qwen-Image, Z-Image) above the size it was trained at: the "
                "position embedding is extrapolated (YaRN, NTK or position interpolation) for each axis larger than the base "
                "size, strongly at the noisy start and back to native for the last steps (kappa = lambda_s * t^lambda_t), so "
                "the layout stays one picture and the detail stays sharp. At or below the base size on both sides the model "
                "runs unchanged.",
    inputs=[In("model", "Model<A>"),
            In("method", "String", default="yarn", choices=list(dype.METHODS),
               description="yarn: interpolate only the slow frequencies (best); ntk: raise the rotary base; pi: shrink positions."),
            In("base_size", "Int", default=1024, min=256, max=4096, step=16,
               description="The model's native side in pixels (1024 for most; Qwen-Image 1328)."),
            In("lambda_s", "Float", default=1.0, min=0.0, max=4.0, step=0.05, advanced=True,
               description="Strength of the extrapolation at the first step (kappa at t = 1)."),
            In("lambda_t", "Float", default=2.0, min=0.0, max=8.0, step=0.05, advanced=True,
               description="How fast it falls back to native over the run (0 keeps it constant)."),
            In("attention_scale", "Bool", default=True, advanced=True,
               description="YaRN's attention temperature 0.1 ln(s) + 1, decaying with kappa.")],
    **_MODEL,
)
def dype_node(ctx: g.Context, *, model: g.ModelHandle, method: str, base_size: int, lambda_s: float, lambda_t: float,
              attention_scale: bool) -> dict:
    if _kind(model) == "discrete":
        raise g.UserError(f"DyPE works on rotary flow DiTs ({dype.KNOWN}); {model.arch} is a UNet model: use Deep shrink")
    return _hooked(model, dype.HOOK, method=str(method), base_size=int(base_size), lambda_s=float(lambda_s),
                   lambda_t=float(lambda_t), attention_scale=bool(attention_scale))


def _unet_only(model: g.ModelHandle, what: str) -> None:
    if _kind(model) == "flow":
        raise g.UserError(f"{what} works on SD UNets (SD 1.5, SDXL); {model.arch} is a flow DiT: use DyPE")


@g.node(
    id="DeepShrink", version="1.1", title="Deep shrink (SD 1.x, SDXL)", category=CATEGORY,
    keywords=["Deep shrink", "kohya", "high resolution fix", "downscale", "PatchModelAddDownscale", "hires", "beyond native"],
    description="Render an SD UNet (SD 1.5, SDXL) above its native size in one pass: for the first part of the run the "
                "features after one input block are downscaled, so the deep blocks lay out one subject at the size they "
                "know, and are scaled back up on the way out. A factor of 1 leaves the model unchanged.",
    inputs=[In("model", "Model<A>"),
            In("block", "Int", default=3, min=0, max=32,
               description="Input block (skip output) after which to shrink: 0 is conv_in; 3 is the first downsampler of SD 1.5 and SDXL."),
            In("factor", "Float", default=2.0, min=1.0, max=8.0, step=0.05),
            In("start_percent", "Float", default=0.0, min=0.0, max=1.0, step=0.01, description="Run progress where shrinking starts.", was=["start"]),
            In("end_percent", "Float", default=0.35, min=0.0, max=1.0, step=0.01, description="Run progress where it stops.", was=["end"]),
            In("after_skip", "Bool", default=True, advanced=True,
               description="Keep that block's own skip output at full size (only what the next block reads is shrunk)."),
            In("downscale_method", "String", default="bicubic", choices=list(unet.DOWN_METHODS), advanced=True),
            In("upscale_method", "String", default="bicubic", choices=list(unet.UP_METHODS), advanced=True)],
    comfy=g.comfy("PatchModelAddDownscale", inputs={}, outputs=["model"],
                  widgets=["block", "factor", "start_percent", "end_percent", "after_skip", "downscale_method", "upscale_method"]),
    **_MODEL,
)
def deep_shrink(ctx: g.Context, *, model: g.ModelHandle, block: int, factor: float, start_percent: float, end_percent: float, after_skip: bool,
                downscale_method: str, upscale_method: str) -> dict:
    _unet_only(model, "Deep shrink")
    if float(factor) == 1.0 or float(end_percent) <= float(start_percent):
        return {"model": _without(model, unet.SHRINK)}
    return _hooked(model, unet.SHRINK, block=int(block), factor=float(factor), start=float(start_percent), end=float(end_percent),
                   after_skip=bool(after_skip), downscale_method=str(downscale_method), upscale_method=str(upscale_method))


@g.node(
    id="HyperTile", version="1.1", title="HyperTile (SD 1.x, SDXL)", category=CATEGORY,
    keywords=["HyperTile", "tiled attention", "speed", "high resolution", "self-attention", "beyond native"],
    description="Run the self-attention of an SD UNet (SD 1.5, SDXL) on tiles of about tile_size pixels at the top UNet "
                "levels: much faster at large sizes, with the local detail kept. SDXL's first level has no attention, so it "
                "needs max_depth 1 or more. A tile size as large as the picture leaves the model unchanged.",
    inputs=[In("model", "Model<A>"),
            In("tile_size", "Int", default=256, min=32, max=2048, step=8, description="Smallest tile side in pixels."),
            In("swap_size", "Int", default=2, min=1, max=128, advanced=True,
               description="How many of the smallest tile layouts each call picks from at random (seeded)."),
            In("max_depth", "Int", default=1, min=0, max=10, description="Deepest UNet level tiled (0: the full-size level only)."),
            In("scale_depth", "Bool", default=False, advanced=True,
               description="Halve the tile side per level, so deeper levels get as many tiles as the top one."),
            In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed(), advanced=True, description="Which tile layouts are drawn.")],
    comfy=g.comfy("HyperTile", inputs={}, outputs=["model"], widgets=["tile_size", "swap_size", "max_depth", "scale_depth"]),
    **_MODEL,
)
def hypertile(ctx: g.Context, *, model: g.ModelHandle, tile_size: int, swap_size: int, max_depth: int, scale_depth: bool,
              seed: int) -> dict:
    _unet_only(model, "HyperTile")
    return _hooked(model, unet.TILE, tile_size=int(tile_size), swap_size=int(swap_size), max_depth=int(max_depth),
                   scale_depth=bool(scale_depth), seed=int(seed))
