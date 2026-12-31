"""The cards of this pack in the model library (`graft.card_decl`): one for each model a person may look for, with its files as versions.
What else a model needs follows from the card's template. `by_hand` marks a version Graft never recommends by itself: an older one, or one
that does another job.
"""

import graft as g

g.declare_card(
    id="vocals-roformer", title="Mel-Band RoFormer", maker="KimberleyJSN", section="music",
    summary="Splits a song into vocals and instrumental",
    tags=["stems", "vocals", "karaoke"], template="stems-vocals",
    versions=[
        {"label": "vocals", "models": ["mel-band-roformer-vocals"]},
    ],
)

g.declare_card(
    id="demucs", title="Demucs v4", maker="Meta", section="music",
    summary="Splits a song into drums, bass, vocals and the rest",
    tags=["stems", "drums", "karaoke"], template="stems-demucs-karaoke",
    versions=[
        {"label": "htdemucs", "models": ["htdemucs"]},
    ],
)
