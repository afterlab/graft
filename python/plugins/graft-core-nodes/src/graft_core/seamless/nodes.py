"""SeamlessTiling and SeamlessTilingVAE: a model and a VAE whose pictures tile."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.family import descriptor as d
from graft_core.family.registry import find_family
from graft_core.sampling import settings

FAMILIES = ("qwen_image", "h3_image")  # the networks that read `seamless.wrap`


def _axes() -> list[In]:
    return [In("tile_x", "Bool", default=True, widget=g.w.toggle(), label="Tile left to right", description="The left and right edges join."),
            In("tile_y", "Bool", default=True, widget=g.w.toggle(), label="Tile top to bottom", description="The top and bottom edges join.")]


def tiling(source: g.ModelHandle, title: str, x: bool, y: bool) -> g.ModelHandle:
    """`source` with the axes its pictures tile along (neither: as if it had never been set)."""
    descriptor = {k: v for k, v in source.descriptor.items() if k != "seamless"}
    others = {k: v for k, v in (descriptor.get(settings.KEY) or {}).items() if k != "seamless"}
    descriptor.pop(settings.KEY, None)
    if others:
        descriptor[settings.KEY] = others
    if x or y:
        descriptor = settings.note({**descriptor, "seamless": {"x": bool(x), "y": bool(y)}}, "seamless", title, {"x": bool(x), "y": bool(y)})
    return d.handle(descriptor)


@g.node(
    id="SeamlessTiling",
    version="1.0",
    title="Seamless tiling",
    category="sampling/advanced",
    keywords=["seamless", "tileable", "texture", "circular", "wrap", "repeat", "pattern", "torus"],
    description="Make a model's pictures tile: the left and right edges, the top and bottom edges, or both join without a seam. For "
                "Qwen-Image (also Edit and Layered) and MiniMax H3-Image. Use Seamless tiling (VAE) on the VAE too. A picture given as a "
                "reference wraps when it has the size of the result. A ControlNet patch beside the model does not wrap.",
    type_params={"A": g.arch()},
    inputs=[In("model", "Model<A>"), *_axes()],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    models=["model"],
)
def seamless_tiling(ctx: g.Context, *, model: g.ModelHandle, tile_x: bool, tile_y: bool) -> dict:
    family = find_family(model.arch)
    if family is None or family.arch not in FAMILIES:
        titles = " and ".join(f.title for f in map(find_family, FAMILIES) if f is not None)
        raise g.Unsupported(f"Seamless tiling works with {titles}, not with {model.arch if family is None else family.title}")
    return {"model": tiling(model, "Seamless tiling", tile_x, tile_y)}


@g.node(
    id="SeamlessTilingVAE",
    version="1.0",
    title="Seamless tiling (VAE)",
    category="latent/vae",
    keywords=["seamless", "tileable", "texture", "circular", "wrap", "repeat", "pattern"],
    description="Make a VAE treat pictures as tiles: at each edge it sees what lies on the other side, so a picture encoded or decoded "
                "with it joins without a seam. For the picture and video VAEs. The picture's sides should be multiples of the model's "
                "step: what is cropped off is missing at the join.",
    type_params={"A": g.arch()},
    inputs=[In("vae", "Vae<A>", label="VAE"), *_axes()],
    outputs=[Out("vae", "Vae<A>", label="VAE", caps_from="vae")],
    device="cpu",
    models=["vae"],
)
def seamless_tiling_vae(ctx: g.Context, *, vae: g.ModelHandle, tile_x: bool, tile_y: bool) -> dict:
    family = find_family(vae.arch)
    if family is not None and family.layout(vae.arch).kind not in ("image", "video"):
        raise g.Unsupported(f"Seamless tiling (VAE) takes the VAE of a picture or video model, not {family.title}'s")
    return {"vae": tiling(vae, "Seamless tiling (VAE)", tile_x, tile_y)}
