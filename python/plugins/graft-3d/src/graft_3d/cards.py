"""The cards of this pack in the model library (`graft.card_decl`): one for each model a person may look for, with its files as versions.
What else a model needs follows from the card's template. `by_hand` marks a version Graft never recommends by itself: an older one, or one
that does another job.
"""

import graft as g

g.declare_card(
    id="real-esrgan", title="Real-ESRGAN", maker="Xintao Wang", section="upscale",
    summary="Enlarges pictures 2 or 4 times, without a prompt",
    tags=["upscale", "picture"], template="recipe-upscale",
    versions=[
        {"label": "4 times", "models": ["realesrgan-x4plus"]},
        {"label": "2 times", "models": ["realesrgan-x2plus"], "by_hand": True},
    ],
)

g.declare_card(
    id="trellis-2", title="TRELLIS.2", maker="Microsoft", section="3d",
    summary="A photo of an object becomes a textured 3D model",
    tags=["mesh", "image to 3d"], template="trellis2-image-to-3d",
    versions=[
        {"label": "512", "models": ["trellis2-shape-flow-512", "trellis2-tex-flow-512"]},
        {"label": "1024", "models": ["trellis2-shape-flow-512", "trellis2-shape-flow-1024", "trellis2-tex-flow-1024"], "by_hand": True},
    ],
)

g.declare_card(
    id="hunyuan3d", title="Hunyuan3D 2.1", maker="Tencent", section="3d",
    summary="A photo of an object becomes a painted 3D model",
    tags=["mesh", "image to 3d", "pbr"], template="hunyuan3d-image-to-3d",
    versions=[
        {"label": "shape and paint", "models": ["hunyuan3d-2.1-shape", "hunyuan3d-paintpbr-v2-1"]},
    ],
)

g.declare_card(
    id="direct3d-v3", title="Direct3D-V3", maker="Nanjing University and DreamTech", section="3d",
    summary="Adds fine detail to a coarse 3D model",
    tags=["mesh", "image to 3d"], template="direct3d-v3-image-to-3d",
    versions=[
        {"label": "1024", "models": ["direct3d-v3-1.1-512", "direct3d-v3-1.1-1024"]},
        {"label": "1536", "models": ["direct3d-v3-1.1-512", "direct3d-v3-1.1-1024", "direct3d-v3-1.1-1536"], "by_hand": True},
    ],
)

g.declare_card(
    id="pixal3d", title="Pixal3D", maker="Tsinghua University and Tencent ARC", section="3d",
    summary="A 3D model that lines up with your photo",
    tags=["mesh", "image to 3d"], template="pixal3d-image-to-3d",
    versions=[
        {"label": "one picture", "models": ["pixal3d-bf16"]},
        {"label": "several views", "models": ["pixal3d-multiview-bf16"], "by_hand": True},
    ],
)

g.declare_card(
    id="flito", title="Apple FLiTo", maker="Apple", section="3d",
    summary="A photo becomes a 3D object in one step",
    tags=["mesh", "splat", "image to 3d"], template="flito-image-to-mesh",
    versions=[
        {"label": "1 step", "models": ["flito_1step_diffusers"]},
    ],
)

g.declare_card(
    id="apple-sharp", title="Apple Sharp", maker="Apple", section="3d",
    summary="One photo becomes a scene you can look around in",
    tags=["splat", "image to 3d"], template="sharp-image-to-splat",
    versions=[
        {"label": "1 pass", "models": ["apple-sharp"]},
    ],
)
