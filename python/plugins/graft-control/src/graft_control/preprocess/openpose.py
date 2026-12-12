"""DWPose to OpenPose maps: an ONNX person detector and whole-body pose model, drawn in the OpenPose colour convention.

onnxruntime runs both models (CPU by default; its CUDA provider when installed, `device`). The annotator models
are ONNX graphs: they hold no code. Besides the `map` the node returns the keypoints as OpenPose JSON
(one object for one image, an array for a batch), in the input image's pixel coordinates.
"""

from __future__ import annotations

from pathlib import Path

import graft as lx
import numpy as np
from graft import In, Out

from graft_control.preprocess import common as c
from graft_control.preprocess.dwpose import detect, draw, keypoints, pose, session

DETECTOR_TAG, POSE_TAG = "dwpose_det", "dwpose_pose"


def analyse(det, pos, frame: np.ndarray, height: int, width: int, *, body: bool, hands: bool, face: bool) -> tuple[np.ndarray, list]:
    """One `[H, W, 3]` frame (already at the working size) -> its pose drawing at that size, and the people found."""
    boxes = detect.detect_people(det, frame)
    people = keypoints.persons(*pose.estimate(pos, frame, boxes)) if len(boxes) else []
    return draw.draw(people, height, width, body=body, hands=hands, face=face), people


@lx.node(
    id="OpenPose",
    version="1.0",
    title="OpenPose (DWPose)",
    category="control/preprocessors",
    keywords=["DWPreprocessor", "OpenposePreprocessor", "dwpose", "pose", "skeleton"],
    description="Whole-body pose map for ControlNets: DWPose keypoints drawn in the OpenPose colours (body, hands, face). "
                "Also returns the keypoints as OpenPose JSON. Runs on onnxruntime: the CPU unless its CUDA provider is installed.",
    inputs=[
        c.image_input(),
        c.model_input("detector", "Person detector (ONNX, YOLOX style)."),
        c.model_input("pose", "Whole-body pose model (ONNX, DWPose)."),
        In("body", "Bool", default=True, description="Draw the body skeleton."),
        In("hands", "Bool", default=True, description="Draw the hands."),
        In("face", "Bool", default=True, description="Draw the face points."),
        c.resolution_input(),
        c.device_input("auto uses onnxruntime's CUDA provider when it is installed, else the CPU."),
        lx.residency_input(),
    ],
    outputs=[Out("map", "Image"), Out("keypoints", "String")],
    device="cpu",
)
def open_pose(ctx: lx.Context, *, image, detector, pose, body, hands, face, resolution, device, residency: str = "auto") -> dict:
    resolution = c.check_resolution(resolution)
    if device not in c.DEVICES:
        raise lx.UserError(f"device must be one of {c.DEVICES}, got {device!r}")
    provider = session.provider_for(device)
    ctx.log.info("DWPose runs on %s", provider)
    frames = c.frames_u8(image)
    det = c.manager_entry(ctx, detector, DETECTOR_TAG, lambda p: session.build(p, provider), extra=provider, residency=residency)
    pos = c.manager_entry(ctx, pose, POSE_TAG, lambda p: session.build(p, provider), extra=provider, residency=residency)
    maps, docs = [], []
    with ctx.models.use(det, pos, device=None):
        for i, frame in enumerate(frames):
            ctx.check_cancelled()
            ctx.progress(i, len(frames), "pose")
            h, w = frame.shape[:2]
            nh, nw = c.work_size(h, w, resolution)
            small = c.resize(frame, nh, nw)
            canvas, people = analyse(det.module, pos.module, small, nh, nw, body=bool(body), hands=bool(hands), face=bool(face))
            if not people:
                ctx.log.warning("no person found in frame %d", i)
            maps.append(c.resize(canvas, h, w))
            docs.append(keypoints.openpose_json(people, w, h, w / nw, body=bool(body), hands=bool(hands), face=bool(face)))
        ctx.progress(len(frames), len(frames), "pose")
    return {"map": c.rgb_map_value(np.stack(maps)), "keypoints": keypoints.dumps(docs)}
