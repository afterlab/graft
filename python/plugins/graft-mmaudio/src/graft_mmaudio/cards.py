"""The cards of this pack in the model library (`graft.card_decl`): one for each model a person may look for, with its files as versions.
What else a model needs follows from the card's template. `by_hand` marks a version Graft never recommends by itself: an older one, or one
that does another job.
"""

import graft as g

g.declare_card(
    id="mmaudio", title="MMAudio", maker="MMAudio authors", section="music",
    summary="Writes the sound for a silent clip",
    tags=["sound effects", "foley", "video to audio"], template="mmaudio-sound-for-video",
    versions=[
        {"label": "large 44 kHz", "models": ["mmaudio-large-44k-v2"]},
    ],
)
