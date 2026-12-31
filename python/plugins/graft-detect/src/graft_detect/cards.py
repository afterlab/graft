"""The cards of this pack in the model library (`graft.card_decl`): one for each model a person may look for, with its files as versions.
What else a model needs follows from the card's template. `by_hand` marks a version Graft never recommends by itself: an older one, or one
that does another job.
"""

import graft as g

g.declare_card(
    id="birefnet", title="BiRefNet", maker="Peng Zheng", section="control", pick=True,
    summary="Cuts people and things out of the background",
    tags=["background", "cut out", "mask", "transparent"], template="remove-background",
    versions=[
        {"label": "general", "models": ["birefnet"]},
    ],
)

g.declare_card(
    id="face-detector", title="YOLOv8 face detector", maker="Bingsu (ADetailer)", section="control",
    summary="Finds the faces that a detail pass draws again",
    tags=["face", "detail", "mask"], template="sdxl-face-detailer",
    versions=[
        {"label": "medium", "models": ["face-yolov8m"]},
    ],
)
