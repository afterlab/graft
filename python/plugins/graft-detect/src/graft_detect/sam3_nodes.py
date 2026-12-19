"""Sam3Segment and Sam3TrackVideo."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit.images import compute_device, mask_of, rgb_of
from graft_detect import sam3_model as sm
from graft_detect.detections import KIND, Detections

DET_TYPE = f"Opaque<{KIND}>"


def _load(ctx: g.Context, sam: g.ModelFileRef, residency: str):
    """The cached detector (bf16 on a GPU, fp32 on the CPU) with its tokenizer."""
    from graft_core.toolkit.text import clip_tokenizer
    from graft_core.toolkit.weights import open_state_dict

    path = Path(ctx.resolve_model(sam))
    device = compute_device(ctx)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    def load() -> torch.nn.Module:
        return sm.build_sam3(open_state_dict(path), sam.name or path.name, device=torch.device("cpu"), dtype=dtype)

    entry = ctx.models.get(f"graft.detect.sam3:{sam.sha256 or path}:{dtype}", arch="sam3", label=sam.name or path.name, load=load, residency=residency)
    return entry, device, clip_tokenizer()


def _prompt(w: int, h: int, *, text: str, boxes: str, negative_boxes: str, points: str, negative_points: str, exemplar: Detections | None) -> sm.Prompt:
    def box_tensor(s: str, what: str) -> torch.Tensor | None:
        items = sm.to_pixels(sm.parse_numbers(s, 4, what), w, h)
        return torch.tensor(items, dtype=torch.float32) if items else None

    pos = box_tensor(boxes, "boxes")
    if exemplar is not None and len(exemplar) > 0:
        ex = exemplar.boxes.float()
        pos = ex if pos is None else torch.cat([pos, ex])
    pts = [tuple(p) for p in sm.to_pixels(sm.parse_numbers(points, 2, "points"), w, h)]
    neg = [tuple(p) for p in sm.to_pixels(sm.parse_numbers(negative_points, 2, "negative_points"), w, h)]
    return sm.Prompt(text=text, boxes=pos, negative_boxes=box_tensor(negative_boxes, "negative_boxes"), points=pts or None, negative_points=neg or None)


def _prompt_inputs(image_port: str) -> list[In]:
    """The prompt inputs; boxes and points are drawn over the image `image_port` holds."""
    boxes, points = g.w.bbox(image_port=image_port), g.w.points(image_port=image_port)
    return [
        In("text", "String", default="", description="What to find, as a short noun phrase (\"person\", \"red jacket\"). Every matching instance is returned."),
        In("boxes", "String", default="", widget=boxes, description="Exemplar boxes `x0,y0,x1,y1; ...` in pixels or 0..1 fractions: find everything that looks like what is inside."),
        In("negative_boxes", "String", default="", advanced=True, widget=boxes, description="Boxes around things that must not be matched, same format."),
        In("points", "String", default="", widget=points, description="Points `x,y; ...` on the wanted instances: only instances containing one of them are kept."),
        In("negative_points", "String", default="", widget=points, description="Points `x,y; ...` on unwanted instances: instances containing one of them are dropped."),
    ]


@g.node(
    id="Sam3Segment",
    version="1.0",
    title="SAM 3 segment",
    category="detail/detect",
    keywords=["sam3", "sam 3", "segment anything 3", "sam3.1", "text segmentation", "segment by text", "grounded sam", "exemplar", "open vocabulary"],
    description="Segment Anything 3: find every instance that matches a text prompt, exemplar boxes, or both, with one mask each. Points keep or "
                "drop instances (a positive point keeps the instances it lands on, a negative point drops them); with points alone the detector "
                "looks for objects and the points choose. `exemplar` takes detections (from Detect or an earlier SAM 3 run) as positive boxes. "
                "Scores are the box score times the model's presence score.",
    inputs=[
        In("image", "Image"),
        In("sam", "ModelFile<sam>", label="SAM 3", widget=g.w.model("sam")),
        *_prompt_inputs("image"),
        In("exemplar", DET_TYPE, optional=True),
        In("threshold", "Float", default=0.5, min=0.0, max=1.0, step=0.01, widget=g.w.slider(), description="Lowest score kept, 0 to 1."),
        In("max_instances", "Int", default=20, min=1, max=200),
        g.residency_input(),
    ],
    outputs=[Out("masks", "List<Mask>"), Out("detections", DET_TYPE), Out("scores", "List<Float>"), Out("mask", "Mask")],
    device="gpu", models=["sam"],
    cache="memory",
)
def sam3_segment(ctx: g.Context, *, image, sam, text, boxes, negative_boxes, points, negative_points, exemplar=None, threshold, max_instances,
                 residency: str = "auto") -> dict:
    frames = rgb_of(image)
    if frames.shape[0] != 1:
        raise g.UserError(f"Sam3Segment takes a single image, got a batch of {frames.shape[0]}; convert the batch to a list and map over it")
    h, w = frames.shape[1:3]
    prompt = _prompt(w, h, text=text, boxes=boxes, negative_boxes=negative_boxes, points=points, negative_points=negative_points, exemplar=exemplar)
    if prompt.empty():
        raise g.UserError("give SAM 3 something to look for: a text prompt, exemplar boxes or points")
    entry, device, tok = _load(ctx, sam, residency)
    with ctx.models.use(entry, device=device):
        net = sm.Sam3(entry.module, tok)
        found = net.detect(frames[0], prompt, net.encode_text(prompt, device), threshold=threshold, max_instances=max_instances, device=device)
    ctx.log.info("SAM 3: %d instance(s) at threshold %.2f", len(found), threshold)
    inst = found.instance_masks()
    return {"masks": [g.MaskValue(inst[i : i + 1].clone()) for i in range(len(found))], "detections": found,
            "scores": [float(s) for s in found.scores], "mask": g.MaskValue(found.union_mask())}


@g.node(
    id="Sam3TrackVideo",
    version="1.1",
    title="SAM 3 track video",
    category="detail/detect",
    keywords=["sam3 video", "track", "video segmentation", "propagate masks", "video masks", "object tracking"],
    description="Follow objects through a clip. The objects are found on `prompt_frame` from a text prompt, exemplar boxes, points or given masks; "
                "the clip is then walked forward to the last frame and backward to the first, matching each object to the detection that overlaps "
                "its previous mask most. An object with no match on a frame has an empty mask there. Detections per frame carry the object number "
                "as their class. Tracking is by detection, so it needs SAM 3 to see the object on every frame.",
    inputs=[
        In("frames", "Image", description="The frames of the clip (Load Video's frames).", was=["video"]),
        In("sam", "ModelFile<sam>", label="SAM 3", widget=g.w.model("sam")),
        In("prompt_frame", "Int", default=0, min=0, description="The frame the prompt is given on; 0 is the first."),
        *_prompt_inputs("frames"),
        In("masks", "Mask", optional=True, description="One mask per object on the prompt frame; they are the starting masks."),
        In("threshold", "Float", default=0.5, min=0.0, max=1.0, step=0.01, widget=g.w.slider(), description="Lowest score kept, 0 to 1."),
        In("max_instances", "Int", default=20, min=1, max=200),
        g.residency_input(),
    ],
    outputs=[Out("masks", "List<Mask>"), Out("detections", f"List<{DET_TYPE}>"), Out("mask", "Mask")],
    device="gpu", models=["sam"],
    cache="memory",
)
def sam3_track_video(ctx: g.Context, *, frames, sam, prompt_frame, text, boxes, negative_boxes, points, negative_points, masks=None, threshold,
                     max_instances, residency: str = "auto") -> dict:
    frames = rgb_of(frames, "frames")
    n, h, w = frames.shape[:3]
    if not 0 <= prompt_frame < n:
        raise g.UserError(f"prompt_frame {prompt_frame} is outside the clip of {n} frame(s)")
    prompt = _prompt(w, h, text=text, boxes=boxes, negative_boxes=negative_boxes, points=points, negative_points=negative_points, exemplar=None)
    given = None
    if masks is not None:
        given = mask_of(masks, "masks") > 0.5
        if given.shape[1:] != (h, w):
            raise g.UserError(f"the masks are {given.shape[2]}x{given.shape[1]} but the clip is {w}x{h}")
        boxes_of_masks = torch.tensor([sm.box_of(m.float()) for m in given], dtype=torch.float32)
        prompt.boxes = boxes_of_masks if prompt.boxes is None else torch.cat([prompt.boxes, boxes_of_masks])
    if prompt.empty():
        raise g.UserError("give SAM 3 something to track: a text prompt, exemplar boxes, points or masks")
    entry, device, tok = _load(ctx, sam, residency)
    per_frame: list[Detections | None] = [None] * n
    with ctx.models.use(entry, device=device):
        net = sm.Sam3(entry.module, tok)
        tracker = sm.Tracker(net, prompt, threshold=threshold, max_instances=max_instances, device=device)
        first = net.detect(frames[prompt_frame], prompt, tracker.text, threshold=threshold, max_instances=max_instances, device=device)
        if given is not None:
            first = Detections(torch.tensor([sm.box_of(m.float()) for m in given]), torch.ones(len(given)), torch.zeros(len(given), dtype=torch.long),
                               ["object"] * len(given), given, w, h)
        ctx.log.info("SAM 3 track: %d object(s) on frame %d", len(first), prompt_frame)
        done = 0
        for order in (range(prompt_frame, n), range(prompt_frame - 1, -1, -1)):
            at_prompt = tracker.start(first)  # both directions begin from the prompt frame's objects
            for t in order:
                ctx.check_cancelled()
                per_frame[t] = at_prompt if t == prompt_frame else tracker.step(frames[t])
                done += 1
                ctx.progress(done, n, "track")
    unions = [d.union_mask() for d in per_frame]
    return {"masks": [g.MaskValue(u) for u in unions], "detections": per_frame, "mask": g.MaskValue(torch.cat(unions))}
