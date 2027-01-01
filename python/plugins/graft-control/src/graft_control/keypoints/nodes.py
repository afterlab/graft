"""Pose editor (keypoints edited in the app's pose editor, over an optional image) and Render pose (keypoints ->
OpenPose control map)."""

from __future__ import annotations

from pathlib import Path

import graft as g
import numpy as np
from graft import In, Out

from graft_control.keypoints import render, value
from graft_control.preprocess import common as c

CATEGORY = "control/pose"
LABELS = {"control/pose": "Pose"}


def _image_size(file) -> tuple[int, int] | None:
    if file is None:
        return None
    from PIL import Image

    try:
        with Image.open(Path(file.path)) as im:
            return im.size
    except OSError as e:
        raise g.UserError(f"cannot read the background image: {e}") from None


@g.node(
    id="PoseEditor",
    version="1.0",
    title="Pose editor",
    category=CATEGORY,
    category_labels=LABELS,
    keywords=["openpose editor", "pose", "skeleton", "keypoints", "posing"],
    description="Body poses as OpenPose keypoints, edited in the pose editor: drag joints over the background image, "
                "add, remove and mirror people, or load OpenPose JSON. While the pose is empty the linked keypoints "
                "(for example from OpenPose (DWPose)) pass through, and after a run the editor opens on them.",
    inputs=[
        In("pose", "String", default="", widget=g.w.pose("background"),
           description="OpenPose keypoint JSON (canvas pixels); empty = the linked keypoints."),
        In("background", "File<image/*>", optional=True, widget=g.w.image(),
           description="The image the editor shows under the pose; a new pose takes its size."),
        In("keypoints", "String", optional=True, link_only=True,
           description="Detected keypoints (OpenPose JSON), used while the pose is empty."),
    ],
    outputs=[Out("keypoints", "String"), Out("width", "Int"), Out("height", "Int"),
             Out("file", "File<application/json>")],  # the keypoints as a file: the app's pose editor reads it
    device="cpu",
    output_node=True,
    writes="session",
)
def pose_editor(ctx: g.Context, *, pose: str = "", background=None, keypoints: str | None = None) -> dict:
    size = _image_size(background) or value.DEFAULT_SIZE
    text = pose if pose and pose.strip() else (keypoints or "")
    frames = value.parse(text, size) or [value.Frame(*size)]
    if not any(f.people for f in frames):
        ctx.log.warning("the pose has no person")
    text = value.dumps(frames)
    path = ctx.temp_path(".json")
    path.write_text(text, encoding="utf-8")
    file = ctx.emit_file(path, "application/json", meta={"mime": "application/json", "width": frames[0].width, "height": frames[0].height})
    return {"keypoints": text, "width": frames[0].width, "height": frames[0].height, "file": file}


@g.node(
    id="RenderPose",
    version="1.0",
    title="Render pose",
    category=CATEGORY,
    category_labels=LABELS,
    keywords=["draw pose", "pose to image", "openpose map", "skeleton image"],
    description="Draw OpenPose keypoints as a control map for OpenPose ControlNets: coloured body limbs, hands and "
                "face points on black. A batch of keypoints gives a batch of maps.",
    inputs=[
        In("keypoints", "String", default="", description="OpenPose keypoint JSON (one object, or an array for a batch)."),
        In("width", "Int", default=0, min=0, max=8192, step=8, description="Map width; 0 = the keypoints' canvas width."),
        In("height", "Int", default=0, min=0, max=8192, step=8, description="Map height; 0 = the keypoints' canvas height."),
        In("body", "Bool", default=True, description="Draw the body skeleton."),
        In("hands", "Bool", default=True, description="Draw the hands."),
        In("face", "Bool", default=True, description="Draw the face points."),
    ],
    outputs=[Out("map", "Image")],
    device="cpu",
)
def render_pose(ctx: g.Context, *, keypoints: str = "", width: int = 0, height: int = 0, body: bool = True,
                hands: bool = True, face: bool = True) -> dict:
    frames = value.parse(keypoints) or [value.Frame(*value.DEFAULT_SIZE)]
    w = int(width) or frames[0].width
    h = int(height) or frames[0].height
    maps = []
    for i, frame in enumerate(frames):
        ctx.check_cancelled()
        maps.append(render.render(frame, h, w, body=bool(body), hands=bool(hands), face=bool(face)))
    return {"map": c.rgb_map_value(np.stack(maps))}
