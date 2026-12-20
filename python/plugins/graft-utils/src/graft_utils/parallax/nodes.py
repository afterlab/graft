"""Parallax nodes: Parallax (image batch) and Parallax Video turn a still and its depth map (Depth Anything 3, near = white)
into a camera move: dolly, truck, pedestal or orbit. What a move uncovers is continued from the background, once per still,
and a move that would uncover more than the picture supports is made smaller."""

from __future__ import annotations

import json
import math

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit.images import check_side, rgb_of
from graft_utils.parallax import camera

g.category_label("video/parallax", "Parallax")

HELP_DEPTH = ("Depth map of the still, near = white (Depth map (Depth Anything 3) with its defaults). One map per image, or one for all; "
              "a map of another size is resized.")


def shared_inputs() -> list[In]:
    return [
        In("depth", "Image", description=HELP_DEPTH),
        In("move", "String", default="dolly in", choices=camera.MOVES, description="The camera move."),
        In("amount", "Float", default=0.25, min=0.0, max=2.0, step=0.01, widget=g.w.slider(),
           description="How far the camera goes, in units of the distance to the nearest point (radians for orbits). A move that would show "
                       "more than the picture and its depth hold is made smaller; the log and the camera path say by how much."),
        In("frames", "Int", default=72, min=1, max=1000, description="Frames to render from a single still. With several images, one frame per image."),
        In("fps", "Float", default=24.0, min=0.001, max=1000.0, step=0.01, description="Frame rate of the result."),
        In("easing", "String", default="smooth", choices=["linear", "smooth", "ease in", "ease out"], description="Speed along the path."),
        In("loop", "String", default="none", choices=["none", "ping-pong", "loop"],
           description="ping-pong goes out and back; loop returns to the start with matching speed so the clip repeats."),
        In("depth_range", "Float", default=4.0, min=1.1, max=50.0, step=0.1, advanced=True,
           description="How much farther the farthest point is than the nearest. Larger = flatter background, stronger parallax on the foreground."),
        In("focus", "Float", default=2.0, min=1.0, max=50.0, step=0.1, advanced=True,
           description="Distance the camera orbits around (nearest point = 1); things there stay put."),
        In("fov", "Float", default=50.0, min=10.0, max=120.0, step=1.0, advanced=True, description="Horizontal field of view in degrees."),
        In("move_x", "Float", default=0.0, min=-2.0, max=2.0, step=0.01, advanced=True, description="Custom move: sideways."),
        In("move_y", "Float", default=0.0, min=-2.0, max=2.0, step=0.01, advanced=True, description="Custom move: down (positive) or up."),
        In("move_z", "Float", default=0.0, min=-2.0, max=2.0, step=0.01, advanced=True, description="Custom move: forward (positive) or back."),
        In("turn", "Float", default=0.0, min=-1.0, max=1.0, step=0.01, advanced=True, description="Custom move: pan in radians."),
        In("zoom", "Float", default=1.0, min=1.0, max=2.0, step=0.01, advanced=True,
           description="Crop in a little so moves show less of what lies outside the still."),
    ]


def depth_map(depth: torch.Tensor, n: int, h: int, w: int) -> torch.Tensor:
    d = rgb_of(depth)[..., :3].mean(-1)  # [B, h, w]
    if d.shape[0] not in (1, n):
        raise g.UserError(f"depth has {d.shape[0]} maps for {n} images; give one map or one per image")
    if d.shape[1:] != (h, w):
        d = torch.nn.functional.interpolate(d[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0]
    return d


def parallax(ctx: g.Context, images: torch.Tensor, depth: torch.Tensor, *, move, amount, frames, fps, easing, loop, depth_range, focus,
             fov, move_x, move_y, move_z, turn, zoom) -> tuple[torch.Tensor, dict]:
    if images.shape[0] == 0:
        raise g.UserError("there is no image to move the camera over")
    if move not in camera.MOVES:
        raise g.UserError(f"move must be one of {', '.join(camera.MOVES)}")
    n_in, h, w, _ = images.shape
    n = n_in if n_in > 1 else int(frames)
    check_side(w, h)
    near = depth_map(depth, n_in, h, w)

    def poses_at(share: float) -> torch.Tensor:
        return camera.path(move, n, amount=amount * share, loop=loop, easing=easing, pivot=float(focus),
                           custom=tuple(share * v for v in (move_x, move_y, move_z, turn)))

    z = max(float(zoom), 1.0)
    share = 1.0
    for i in range(0, n_in, max(1, math.ceil(n_in / 8))):  # one limit for the whole clip
        ctx.check_cancelled()
        share = min(share, camera.support(images[i], near[i if near.shape[0] > 1 else 0], poses_at, far=depth_range, fov=fov, zoom=z))
    poses = poses_at(share)
    asked = {"amount": amount} if move != "custom" else {"move_x": move_x, "move_y": move_y, "move_z": move_z, "turn": turn}
    used = {k: round(float(v) * share, 4) for k, v in asked.items()}
    if share < 1.0:
        ctx.log.warning("%s limited to %.0f%% of what was asked (%s): a larger move would show more than this picture and its depth hold",
                        move, 100 * share, ", ".join(f"{k} {v:g}" for k, v in used.items()))
    out = torch.empty(n, h, w, 3, dtype=torch.float32)
    scene = None
    for i in range(n):
        ctx.check_cancelled()
        if scene is None or n_in > 1:  # the hidden background is made once per still, so it stays the same from frame to frame
            scene = camera.Scene(images[i if n_in > 1 else 0], near[i if near.shape[0] > 1 else 0], poses if n_in == 1 else poses[i : i + 1],
                                 far=depth_range, fov=fov, size=(w, h), zoom=z)
        out[i] = scene.render(poses[i])
        ctx.progress(i + 1, n, "parallax")
    info = {"move": move, "asked": {k: float(v) for k, v in asked.items()}, "used": used, "limited": share < 1.0,
            "frames": n, "fps": float(fps), "size": [w, h],
            "camera": [[round(v, 4) for v in p] for p in poses.tolist()]}
    return out, info


KEYWORDS = ["parallax", "2.5D", "depth", "camera move", "dolly", "ken burns", "orbit", "truck", "3D photo", "depth animation", "photo motion"]
DESC = ("Turns a still and its depth map into a camera move (dolly, truck, pedestal or orbit) with real parallax: near things shift "
        "more than far ones. The background that a move uncovers is continued from what is around it. A move larger than the picture "
        "and its depth support is made smaller, and the log says so. The camera path comes out as JSON.")


@g.node(
    id="Parallax",
    version="1.0",
    title="Parallax",
    category="video/parallax",
    keywords=KEYWORDS,
    description=DESC + " Gives an image batch.",
    inputs=[In("image", "Image", description="One image, rendered over several frames, or a batch with one frame each."), *shared_inputs()],
    outputs=[Out("image", "Image"), Out("camera", "String", label="camera path (JSON)")],
    device="cpu",
)
def parallax_images(ctx: g.Context, *, image, depth, move, amount, frames, fps, easing, loop, depth_range, focus, fov, move_x, move_y,
                    move_z, turn, zoom) -> dict:
    out, info = parallax(ctx, rgb_of(image), depth, move=move, amount=amount, frames=frames, fps=fps, easing=easing, loop=loop,
                         depth_range=depth_range, focus=focus, fov=fov, move_x=move_x, move_y=move_y, move_z=move_z, turn=turn, zoom=zoom)
    return {"image": g.ImageValue(out), "camera": json.dumps(info, separators=(",", ":"))}


@g.node(
    id="ParallaxVideo",
    version="1.0",
    title="Parallax (video)",
    category="video/parallax",
    keywords=KEYWORDS,
    description=DESC + " Gives a Video.",
    inputs=[In("image", "Image", description="One image, rendered over several frames, or a batch with one frame each."), *shared_inputs()],
    outputs=[Out("video", "Video"), Out("camera", "String", label="camera path (JSON)")],
    device="cpu",
)
def parallax_video(ctx: g.Context, *, image, depth, move, amount, frames, fps, easing, loop, depth_range, focus, fov, move_x, move_y,
                   move_z, turn, zoom) -> dict:
    out, info = parallax(ctx, rgb_of(image), depth, move=move, amount=amount, frames=frames, fps=fps, easing=easing, loop=loop,
                         depth_range=depth_range, focus=focus, fov=fov, move_x=move_x, move_y=move_y, move_z=move_z, turn=turn, zoom=zoom)
    return {"video": g.VideoValue(frames=out, fps=float(fps)), "camera": json.dumps(info, separators=(",", ":"))}
