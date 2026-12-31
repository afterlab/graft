"""The cards of this pack in the model library (`graft.card_decl`): one for each model a person may look for, with its files as versions.
What else a model needs follows from the card's template. `by_hand` marks a version Graft never recommends by itself: an older one, or one
that does another job.
"""

import graft as g

g.declare_card(
    id="controlnet-canny", title="ControlNet Canny for SD 1.5", maker="Lvmin Zhang", section="control",
    summary="New pictures along the outlines of yours",
    tags=["controlnet", "edges", "outline"], template="sd15-controlnet",
    versions=[
        {"label": "fp16", "models": ["controlnet-sd15-canny"]},
    ],
)

g.declare_card(
    id="depth-anything-v2", title="Depth Anything V2", maker="Depth Anything", section="control",
    summary="Shows how far away each part of a picture is",
    tags=["depth", "controlnet"], template="depth-map",
    versions=[
        {"label": "small", "models": ["depth-anything-v2-small"]},
    ],
)

g.declare_card(
    id="depth-anything-3", title="Depth Anything 3", maker="Depth Anything", section="control",
    summary="Depth and camera positions for a whole clip",
    tags=["depth", "camera", "parallax"], template="parallax-from-depth",
    versions=[
        {"label": "large 1.1", "models": ["depth-anything-3-large-1.1"]},
    ],
)
