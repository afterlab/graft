"""The cards of this pack in the model library (`graft.card_decl`): one for each model a person may look for, with its files as versions.
What else a model needs follows from the card's template. `by_hand` marks a version Graft never recommends by itself: an older one, or one
that does another job.
"""

import graft as g

g.declare_card(
    id="hunyuan-video-text", title="HunyuanVideo 1.5, from text", maker="Tencent", section="video",
    summary="Short 480p clips from a prompt, with an upscale to 720p",
    tags=["text to video"], template="hunyuan-video15-text-to-video",
    versions=[
        {"label": "fp8", "models": ["hunyuan-video15-t2v-480p-fp8"]},
    ],
    extras=["hunyuan-video15-sr-720p-fp8", "hunyuan-video15-upsampler-720p"],
)

g.declare_card(
    id="hunyuan-video-picture", title="HunyuanVideo 1.5, from a picture", maker="Tencent", section="video",
    summary="Animates a still picture at 480p, in 8 steps",
    tags=["image to video", "few steps"], template="hunyuan-video15-image-to-video",
    versions=[
        {"label": "fp8", "models": ["hunyuan-video15-i2v-480p-fp8"]},
    ],
)
