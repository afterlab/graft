"""The cards of this pack in the model library (`graft.card_decl`): one for each model a person may look for, with its files as versions.
What else a model needs follows from the card's template. `by_hand` marks a version Graft never recommends by itself: an older one, or one
that does another job.
"""

import graft as g

g.declare_card(
    id="seedvr2", title="SeedVR2", maker="ByteDance", section="upscale", pick=True,
    summary="Repairs and enlarges pictures and clips in one step",
    tags=["upscale", "restore", "video"], template="seedvr2-upscale",
    versions=[
        {"label": "7B fp8", "models": ["seedvr2-7b-fp8"]},
        {"label": "7B sharp fp8", "models": ["seedvr2-7b-sharp-fp8"], "by_hand": True},
        {"label": "3B fp16", "models": ["seedvr2-3b-fp16"]},
        {"label": "3B fp8", "models": ["seedvr2-3b-fp8"]},
    ],
)

g.declare_card(
    id="kandinsky-imagesr", title="Kandinsky ImageSR 2.0", maker="Kandinsky Lab", section="upscale",
    summary="Enlarges a picture 2 or 4 times, with adjustable creativity",
    tags=["upscale", "picture"], template="kandinsky-imagesr-upscale",
    versions=[
        {"label": "4B", "models": ["kandinsky-imagesr-2.0"]},
        {"label": "Flash 2B", "models": ["kandinsky-imagesr-2.0-flash"]},
    ],
)

g.declare_card(
    id="kandinsky-vsr", title="Kandinsky VSR 2.0", maker="Kandinsky Lab", section="upscale",
    summary="Enlarges video 2, 2.25 or 4 times, in overlapping tiles",
    tags=["upscale", "video"], template="kandinsky-vsr-video-upscale",
    versions=[
        {"label": "bf16", "models": ["kandinsky-vsr-2.0"]},
    ],
)

g.declare_card(
    id="relayvsr", title="RelayVSR", maker="kopper", section="upscale",
    summary="Enlarges long clips 2 or 4 times, as a stream",
    tags=["upscale", "video"], template="relayvsr-video-upscale",
    versions=[
        {"label": "4 times", "models": ["relayvsr-x4-int8", "relayvsr-x4-decoder"]},
        {"label": "2 times", "models": ["relayvsr-x2-int8", "relayvsr-x2-decoder"], "by_hand": True},
    ],
)

g.declare_card(
    id="obssplat", title="ObsSplat", maker="LatrixLabs", section="upscale", pick=True,
    summary="Enlarges a clip 2 to 8 times and adds frames in between",
    tags=["upscale", "video", "frame interpolation", "smooth"], template="obssplat-upscale-video",
    versions=[
        {"label": "x2 to x8", "models": ["obssplat"]},
    ],
)

g.declare_card(
    id="taomate-refvsr", title="TaoMate-RefVSR", maker="TaoLive AIGC (Taobao and Tmall Group)", section="upscale",
    summary="Enlarges a clip with a prompt and reference pictures",
    tags=["upscale", "video", "references"], template="taomate-refvsr-upscale",
    versions=[
        {"label": "fp32", "models": ["taomate-refvsr"]},
    ],
)

g.declare_card(
    id="face-restore", title="GFPGAN and RestoreFormer++", maker="Tencent ARC and others", section="upscale",
    summary="Repairs small, old or blurred faces",
    tags=["face", "restore", "portrait"], template="face-restore",
    versions=[
        {"label": "GFPGAN v1.4", "models": ["gfpgan-v1-4"]},
        {"label": "RestoreFormer++", "models": ["restoreformer-plus-plus"], "by_hand": True},
    ],
)

g.declare_card(
    id="overtone", title="Overtone", maker="mrfakename", section="upscale",
    summary="Gives compressed music its high notes back, at 48 kHz",
    tags=["audio", "restore", "music"], template="overtone-restore-audio",
    versions=[
        {"label": "base", "models": ["overtone-base"]},
        {"label": "small", "models": ["overtone-small"]},
    ],
)
