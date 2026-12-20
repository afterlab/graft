"""One Preprocessor node with a mode switch over every control preprocessor.

Each mode runs the same code as its own node with that node's defaults, so a graph can pick the preprocessor by a
widget (or a template can expose it). The weights a mode needs go in `model`; openpose also takes the pose model in
`pose_model` (`model` is then the person detector); normal takes a depth annotator (Depth Anything V2) in `model`
and draws the normal map of its depth; scribble uses HED weights when given, else the xdog filter. canny, tile and
scribble without weights need no model.
"""

from __future__ import annotations

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_control.preprocess import anime, canny, depth, lineart, mlsd, normal, openpose, scribble, seg, softedge, tile
from graft_control.preprocess import common as c
from graft_control.preprocess.dwpose import session

MODES = ["canny", "depth", "lineart", "lineart_anime", "openpose", "softedge", "tile", "normal", "scribble", "mlsd", "seg"]
NEEDS = {
    "depth": "a Depth Anything V2 annotator", "lineart": "line-art generator weights", "lineart_anime": "Anime2Sketch generator weights",
    "openpose": "the person detector (model) and the pose model (pose_model)", "softedge": "HED weights",
    "normal": "a Depth Anything V2 annotator", "mlsd": "M-LSD large weights", "seg": "UperNet ConvNeXt weights",
}
# The detected sub-type whose files the model picker offers per mode (lineart takes two, so it offers every annotator).
RELEASES = {"depth": "depth_anything_v2", "normal": "depth_anything_v2", "lineart_anime": "lineart_anime", "openpose": "dwpose_det",
            "softedge": "hed", "scribble": "hed", "mlsd": "mlsd", "seg": "upernet"}


@g.node(
    id="Preprocessor",
    version="1.0",
    title="Preprocessor",
    category="control/preprocessors",
    keywords=["AIO_Preprocessor", "preprocessor", "control map", "annotator", "all preprocessors"],
    description="Every control preprocessor behind one mode switch: canny, depth, lineart, lineart_anime, openpose, softedge, "
                "tile, normal, scribble, mlsd, seg. Each mode runs with its node's defaults; weights go in model "
                "(openpose also pose_model). Use the single nodes for their other settings.",
    inputs=[
        c.image_input(),
        In("mode", "String", default="canny", choices=MODES, description="Which preprocessor to run."),
        In("model", "ModelFile<annotator>", optional=True, widget=g.w.model("annotator", arch_from=("mode", RELEASES)),
           description="The annotator weights of the mode (none for canny, tile, scribble without HED)."),
        In("pose_model", "ModelFile<annotator>", optional=True, widget=g.w.model("annotator", "dwpose_pose"),
           description="openpose only: the whole-body pose model (model is the person detector)."),
        c.resolution_input(),
        c.device_input(),
        g.residency_input(),
    ],
    outputs=[Out("map", "Image")],
    device="gpu", models=["model", "pose_model"],
)
def preprocessor(ctx: g.Context, *, image, mode: str = "canny", model=None, pose_model=None, resolution: int = 1024,
                 device: str = "auto", residency: str = "auto") -> dict:
    if mode not in MODES:
        raise g.UserError(f"mode must be one of {MODES}, got {mode!r}")
    resolution = c.check_resolution(resolution)
    frames = c.frames_u8(image)
    if mode in NEEDS and (model is None or (mode == "openpose" and pose_model is None)):
        raise g.UserError(f"mode {mode} needs {NEEDS[mode]}")

    if mode == "canny":
        return {"map": c.map_value(canny.canny_map(frames, 100, 200, resolution))}
    if mode == "tile":
        return {"map": c.rgb_map_value(frames)}  # the tile node's defaults (no down-scale, no blur) return the image
    if mode == "scribble" and model is None:
        maps = c.per_frame(frames, resolution, lambda f: scribble.xdog_lines(f, 0.5), ctx=ctx, activity="scribble")
        return {"map": c.map_value(maps)}

    if mode == "openpose":
        if device not in c.DEVICES:
            raise g.UserError(f"device must be one of {c.DEVICES}, got {device!r}")
        provider = session.provider_for(device)
        det = session.entry(ctx, model, openpose.DETECTOR_TAG, provider, residency)
        pos = session.entry(ctx, pose_model, openpose.POSE_TAG, provider, residency)
        maps = []
        with ctx.models.use(det, pos, device=session.use_device(provider)):
            for i, frame in enumerate(frames):
                ctx.check_cancelled()
                ctx.progress(i, len(frames), "pose")
                h, w = frame.shape[:2]
                nh, nw = c.work_size(h, w, resolution)
                canvas, _ = openpose.analyse(det.module, pos.module, c.resize(frame, nh, nw), nh, nw, body=True, hands=True, face=True)
                maps.append(c.resize(canvas, h, w))
        return {"map": c.rgb_map_value(np.stack(maps))}

    dev = c.torch_device(ctx, device)
    tags = {"depth": (depth.TAG, depth.build), "normal": (depth.TAG, depth.build), "lineart": (lineart.TAG, lineart.build),
            "lineart_anime": (anime.TAG, anime.build), "softedge": (softedge.TAG, softedge.build),
            "scribble": (softedge.TAG, softedge.build), "mlsd": (mlsd.TAG, mlsd.build), "seg": (seg.TAG, seg.build)}
    tag, build = tags[mode]
    entry = c.manager_entry(ctx, model, tag, build, residency=residency)
    with ctx.models.use(entry, device=dev), torch.inference_mode():
        net = entry.module
        if mode == "depth":
            return {"map": c.map_value(depth.depth_frames(net, frames, resolution, dev, ctx))}
        if mode == "normal":
            d = depth.depth_frames(net, frames, resolution, dev, ctx)
            return {"map": c.rgb_map_value(normal.normal_frames(d, 1.0, "controlnet", resolution))}
        if mode == "lineart":
            return {"map": c.map_value(lineart.lineart_frames(net, frames, resolution, dev, True, ctx))}
        if mode == "lineart_anime":
            return {"map": c.map_value(anime.anime_lines(net, frames, resolution, dev, True, ctx))}
        if mode == "softedge":
            return {"map": c.map_value(c.per_frame(frames, resolution, lambda f: softedge.hed_edge(net, f, dev, True),
                                                    ctx=ctx, activity="hed"))}
        if mode == "scribble":
            return {"map": c.map_value(scribble.scribble_frames(frames, resolution, lambda f: softedge.hed_edge(net, f, dev, False),
                                                                0.5, False, ctx))}
        if mode == "mlsd":
            return {"map": c.map_value(c.per_frame(frames, resolution, lambda f: mlsd.mlsd_lines(net, f, dev, 0.1, 20.0),
                                                    ctx=ctx, activity="mlsd"))}
        return {"map": c.rgb_map_value(seg.segment_frames(net, frames, resolution, dev, ctx))}
