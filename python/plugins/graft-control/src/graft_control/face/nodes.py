"""FaceSimilarity: how alike the faces of two images are (ArcFace cosine), the identity check for InstantID and PuLID."""

from __future__ import annotations

import json

import graft as g
from graft import In, Out

from graft_control.face import analysis
from graft_control.face import models as fm
from graft_control.preprocess import common as c


@g.node(
    id="FaceSimilarity",
    version="1.1",
    title="Face similarity",
    category="conditioning/identity",
    keywords=["face similarity", "identity score", "ArcFace", "face distance", "insightface"],
    description="How alike two faces are: the cosine of their ArcFace embeddings (1 = same embedding; different people are "
                "usually below 0.3, the same person above 0.5). The largest face of the reference is compared with the largest "
                "face of every image of the batch: similarity is the mean over the images with a face (0 when none has one), scores_text a JSON "
                "list with one score per image (null where no face was found).",
    inputs=[
        In("reference", "Image", description="The face to compare with (its first image)."),
        In("images", "Image", description="One or more images; each one's largest face is scored."),
        fm.detector_input(),
        fm.recognizer_input(),
        fm.device_input(),
        g.residency_input(),
    ],
    outputs=[Out("similarity", "Float"), Out("scores_text", "String", was=["scores"])],
    device="cpu",
    cache="none",
    output_node=True,
    writes="session",
)
def face_similarity(ctx: g.Context, *, reference, images, face_detector, face_recognizer, device, residency: str = "auto") -> dict:
    ref = c.frames_u8(reference)[0]
    frames = c.frames_u8(images)
    det, rec, run_on = fm.sessions(ctx, face_detector, face_recognizer, device, residency)
    with ctx.models.use(det, rec, device=run_on):
        anchor = analysis.analyse(det.module, rec.module, ref)
        if anchor is None:
            raise g.UserError("reference: no face found")
        scores: list[float | None] = []
        for i, frame in enumerate(frames):
            ctx.check_cancelled()
            face = analysis.analyse(det.module, rec.module, frame)
            scores.append(None if face is None else round(analysis.cosine(anchor, face), 4))
            if face is None:
                ctx.log.warning("image %d: no face found", i)
    found = [s for s in scores if s is not None]
    mean = float(sum(found) / len(found)) if found else 0.0
    ctx.log.info("face similarity (ArcFace cosine) to the reference: %s; mean %.4f", ", ".join("none" if s is None else f"{s:.4f}" for s in scores),
                 mean)
    return {"similarity": mean, "scores_text": json.dumps(scores)}
