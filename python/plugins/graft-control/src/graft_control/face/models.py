"""Model inputs and model-manager entries of the face models: ONNX sessions for the detector and recognizer (keyed by
file and provider, built on first use, as the pose annotators are) and the shared node inputs."""

from __future__ import annotations

import graft as g
from graft import In

from graft_control.preprocess import common as c
from graft_control.preprocess.dwpose import session

DETECTOR_TAG, RECOGNIZER_TAG = "face_scrfd", "face_arcface"


def detector_input() -> In:
    return In("face_detector", "ModelFile<annotator>", label="Face detector", widget=g.w.model("annotator", "scrfd"),
              description="Face detector with five keypoints: SCRFD (ONNX) from the antelopev2 set.")


def recognizer_input() -> In:
    return In("face_recognizer", "ModelFile<annotator>", label="Face recognizer", widget=g.w.model("annotator", "arcface"),
              description="ArcFace face recognizer (ONNX, 112 x 112 input, 512-wide embedding) from the antelopev2 set.")


def device_input() -> In:
    return c.device_input("Where the face models run: auto uses onnxruntime's CUDA provider when it is installed, else the CPU.")


def sessions(ctx: g.Context, detector: g.ModelFileRef, recognizer: g.ModelFileRef | None, device: str, residency: str = "auto"):
    """`(detector, recognizer, device)`: model-manager entries (recognizer None when not given) and the `device` of the
    `ctx.models.use(...)` they run in."""
    if device not in c.DEVICES:
        raise g.UserError(f"device must be one of {c.DEVICES}, got {device!r}")
    provider = session.provider_for(device)
    det = session.entry(ctx, detector, DETECTOR_TAG, provider, residency)
    rec = None if recognizer is None else session.entry(ctx, recognizer, RECOGNIZER_TAG, provider, residency)
    ctx.log.info("face models run on %s", provider)
    return det, rec, session.use_device(provider)
