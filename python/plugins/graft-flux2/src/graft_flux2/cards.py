"""The cards of this pack in the model library (`graft.card_decl`): one for each model a person may look for, with its files as versions.
What else a model needs follows from the card's template. `by_hand` marks a version Graft never recommends by itself: an older one, or one
that does another job.
"""

import graft as g

g.declare_card(
    id="flux-2-dev", title="FLUX.2 dev", maker="Black Forest Labs", section="pictures",
    summary="The large FLUX.2: draws, edits and combines pictures",
    tags=["edit", "references"], template="flux2-dev-text-to-image",
    versions=[
        {"label": "Q4", "models": ["flux2-dev-q4"]},
        {"label": "Q3", "models": ["flux2-dev-q3"]},
    ],
)

g.declare_card(
    id="flux-2-klein", title="FLUX.2 klein 4B", maker="Black Forest Labs", section="pictures", pick=True,
    summary="Pictures and edits in 4 steps, for cards with less memory",
    tags=["edit", "few steps", "small"], template="flux2-klein-text-to-image",
    versions=[
        {"label": "bf16", "models": ["flux2-klein-4b"]},
    ],
)

g.declare_card(
    id="flux-3-klein", title="FLUX 3 Image Klein", maker="Black Forest Labs", section="pictures", pick=True,
    summary="Reads long, detailed descriptions and draws in 16 steps",
    tags=["layout", "references", "edit"], template="flux3-klein-text-to-image",
    versions=[
        {"label": "Q8", "models": ["flux3-klein-q8"]},
        {"label": "Q4", "models": ["flux3-klein-q4"]},
    ],
)
