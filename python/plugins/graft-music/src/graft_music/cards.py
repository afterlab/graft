"""The cards of this pack in the model library (`graft.card_decl`): one for each model a person may look for, with its files as versions.
What else a model needs follows from the card's template. `by_hand` marks a version Graft never recommends by itself: an older one, or one
that does another job.
"""

import graft as g

g.declare_card(
    id="ace-step", title="ACE-Step 1.5", maker="ACE Studio and StepFun", section="music", pick=True,
    summary="A full song from a style and lyrics, in 8 steps",
    tags=["song", "lyrics", "music"], template="ace-step-song",
    versions=[
        {"label": "turbo", "models": ["ace-step-15-turbo"]},
    ],
)

g.declare_card(
    id="ace-music-flash", title="ACE Music V1 Flash", maker="ACE Music", section="music",
    summary="Songs that play while they are made, with an editable score",
    tags=["song", "lyrics", "music", "streaming", "score"], template="ace-flash-song",
    versions=[
        {"label": "Flash", "models": ["ace-flash-dit"]},
    ],
)

g.declare_card(
    id="minimax-music-3", title="MiniMax Music 3", maker="MiniMax", section="music",
    summary="Songs of up to 5 minutes from a description and lyrics",
    tags=["song", "lyrics", "music"], template="minimax-music3-song",
    versions=[
        {"label": "fp16", "models": ["minimax-music3-dit"]},
    ],
)

g.declare_card(
    id="yue-2", title="YuE2 3B", maker="M-A-P", section="music",
    summary="Songs from lyrics and tags, through a score you can edit",
    tags=["song", "lyrics", "music", "score"], template="yue2-song",
    versions=[
        {"label": "3B", "models": ["yue2-3b"]},
    ],
)

g.declare_card(
    id="stable-audio-3", title="Stable Audio 3 small", maker="Stability AI", section="music",
    summary="Music clips of up to two minutes, in 8 steps",
    tags=["music", "loop"], template="stable-audio-3-music",
    versions=[
        {"label": "music", "models": ["stable-audio-3-small-music"]},
    ],
)

g.declare_card(
    id="moss-soundeffect", title="MOSS-SoundEffect", maker="OpenMOSS", section="music",
    summary="Sound effects and ambience of up to 30 seconds",
    tags=["sound effects", "foley", "ambience"], template="moss-sound-effect",
    versions=[
        {"label": "v2.0", "models": ["moss-soundeffect-v2-dit"]},
    ],
)
