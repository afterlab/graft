"""The cards of this pack in the model library (`graft.card_decl`): one for each model a person may look for, with its files as versions.
What else a model needs follows from the card's template. `by_hand` marks a version Graft never recommends by itself: an older one, or one
that does another job.
"""

import graft as g

g.declare_card(
    id="ltx-2-5", title="LTX-2.5", maker="Lightricks", section="video", pick=True,
    summary="Video with matching sound from text or a picture, in 8 steps",
    tags=["sound", "text to video", "image to video", "few steps"], template="ltx-2.5-text-to-video",
    versions=[
        {"label": "Q8", "models": ["ltx-25-distilled-q8"]},
        {"label": "Q4", "models": ["ltx-25-distilled-q4"]},
        {"label": "Q3", "models": ["ltx-25-distilled-q3"]},
    ],
)

g.declare_card(
    id="sana-video-2-5", title="SANA-Video 2.5", maker="NVIDIA", section="video",
    summary="Video with speech and music from one prompt, 5 to 15 seconds",
    tags=["sound", "speech", "text to video"], template="sana-video-2.5-text-to-video",
    versions=[
        {"label": "few-step int8", "models": ["sana-video-25-fewstep-int8"]},
        {"label": "few-step bf16", "models": ["sana-video-25-fewstep"]},
        {"label": "base bf16", "models": ["sana-video-25-base"], "by_hand": True},
    ],
)
