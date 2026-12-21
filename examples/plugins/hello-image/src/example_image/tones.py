"""Split tones: a node whose outputs follow a setting (`Out(when=...)`)."""

from __future__ import annotations

import graft as g
from graft import In, Out


@g.node(
    id="SplitTones",
    version="1.0",
    title="Split tones",
    category="examples/image",
    description="The dark and the bright part of an image, each on its own black picture. Both together are the image again.",
    inputs=[
        In("image", "Image"),
        In("keep", "String", default="both", choices=["both", "shadows", "highlights"], description="The parts to give."),
        In("split", "Float", default=0.5, min=0.0, max=1.0, step=0.05, widget=g.w.slider(), description="The brightness where the two meet."),
    ],
    outputs=[
        # Each output is on the node only with the settings it names. Without `when` an output is always there.
        Out("shadows", "Image", when={"keep": ["both", "shadows"]}),
        Out("highlights", "Image", when={"keep": ["both", "highlights"]}),
    ],
    device="any",
)
def split_tones(ctx: g.Context, *, image: g.ImageValue, keep: str, split: float) -> dict:
    x = image.tensor
    bright = x[..., :3].mean(dim=-1, keepdim=True) >= split
    parts = {}
    if keep != "highlights":
        parts["shadows"] = g.ImageValue(x * ~bright)
    if keep != "shadows":
        parts["highlights"] = g.ImageValue(x * bright)
    return parts
