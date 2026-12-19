"""Auto-reframe nodes: Reframe (image batch) and Reframe Video crop to 9:16, 4:5 or 1:1 following a subject mask
(a SAM 3 mask or the union mask of person detections, one per frame), smoothed over time."""

from __future__ import annotations

import json

import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.toolkit.images import check_side, mask_of, rgb_of
from graft_utils.reframe import track

g.category_label("video/reframe", "Reframe")

HELP_MASK = ("The subject to follow, one mask per frame: SAM 3 masks, or the mask of Detect (a person model) run on each frame "
             "(Map, then List to Batch). One mask applies to every frame. While nothing is found the window glides from the last position to "
             "the next one; when nothing is found in the whole clip, or without a mask, it stays centred.")


def shared_inputs() -> list[In]:
    return [
        In("aspect", "String", default="9:16", choices=list(track.ASPECTS), description="Aspect ratio of the result."),
        In("subject", "Mask", optional=True, description=HELP_MASK),
        In("zoom", "Float", default=1.0, min=1.0, max=4.0, step=0.05, widget=g.w.slider(),
           description="1 keeps the largest window that fits; higher crops tighter around the subject."),
        In("smoothing", "Float", default=0.6, min=0.0, max=10.0, step=0.05, description="Seconds of smoothing of the camera path; 0 follows every frame."),
        In("max_speed", "Float", default=0.0, min=0.0, max=20.0, step=0.1, advanced=True,
           description="Fastest pan in windows per second; 0 = unlimited."),
        In("follow", "String", default="centroid", choices=["centroid", "box"], advanced=True,
           description="Follow the centre of mass of the mask or the centre of its bounding box."),
        In("threshold", "Float", default=0.5, min=0.0, max=1.0, step=0.01, advanced=True, description="Mask value counted as subject."),
        In("height", "Int", default=0, min=0, max=8192, step=2, advanced=True,
           description="Height of the result in pixels (width follows the aspect, rounded to even); 0 keeps the window's own size."),
    ]


def reframe(ctx: g.Context, frames: torch.Tensor, fps: float, *, aspect, subject, zoom, smoothing, max_speed, follow, threshold,
            height) -> tuple[torch.Tensor, dict]:
    if frames.shape[0] == 0:
        raise g.UserError("there are no frames to reframe")
    if aspect not in track.ASPECTS:
        raise g.UserError(f"aspect must be one of {', '.join(track.ASPECTS)}")
    n, h, w, _ = frames.shape
    fps = float(fps) if fps and fps > 0 else 24.0
    size = track.window_size(w, h, track.ASPECTS[aspect], zoom)
    masks = None if subject is None else mask_of(subject, "subject")
    pts, missing = track.fill_gaps(track.subject_points(masks, n, threshold=threshold, follow=follow))
    wins = track.crop_windows(pts, w, h, size, fps, smoothing=smoothing, max_speed=max_speed)
    if height:
        out_h = int(height)
        out_w = max(2, int(round(out_h * size[0] / size[1] / 2)) * 2)
    else:
        out_w, out_h = max(1, int(round(size[0]))), max(1, int(round(size[1])))
    check_side(out_w, out_h)
    out = torch.empty(n, out_h, out_w, 3, dtype=torch.float32)
    for i in range(n):
        ctx.check_cancelled()
        x0, y0, cw, ch = wins[i].tolist()
        out[i] = sample(frames[i].cpu(), x0, y0, cw, ch, out_w, out_h)  # a clip fresh from a VAE is still on the card
        ctx.progress(i + 1, n, "reframe")
    info = {"aspect": aspect, "source": [w, h], "size": [out_w, out_h], "frames": n, "frames_without_subject": missing,
            "windows": [[round(v, 2) for v in r] for r in wins.tolist()]}
    return out, info


def sample(frame: torch.Tensor, x0: float, y0: float, cw: float, ch: float, out_w: int, out_h: int) -> torch.Tensor:
    """The window (x0, y0, cw, ch) of an [H, W, 3] frame resampled to out_w x out_h (bilinear, area when shrinking)."""
    h, w, _ = frame.shape
    t = frame.permute(2, 0, 1)[None].float()
    if cw <= out_w + 0.5 and ch <= out_h + 0.5 and abs(cw - round(cw)) < 1e-3 and abs(x0 - round(x0)) < 1e-3 and abs(y0 - round(y0)) < 1e-3 \
            and (round(cw), round(ch)) == (out_w, out_h):
        xi, yi = int(round(x0)), int(round(y0))
        return t[0, :, yi : yi + out_h, xi : xi + out_w].permute(1, 2, 0)
    # affine grid sampling of the exact (sub-pixel) window
    sx, sy = cw / w, ch / h
    cx, cy = (x0 + cw / 2) / w * 2 - 1, (y0 + ch / 2) / h * 2 - 1
    theta = torch.tensor([[[sx, 0.0, cx], [0.0, sy, cy]]], dtype=torch.float32)
    if cw > out_w * 1.5 or ch > out_h * 1.5:  # shrinking a lot: box-filter first so thin detail does not alias
        f = max(cw / out_w, ch / out_h)
        k = int(f)
        if k >= 2:
            t = F.avg_pool2d(t, k, k, ceil_mode=True)
    grid = F.affine_grid(theta, (1, 3, out_h, out_w), align_corners=False)
    return F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0).clamp(0.0, 1.0)


def info_text(info: dict) -> str:
    return json.dumps(info, separators=(",", ":"))


@g.node(
    id="Reframe",
    version="1.0",
    title="Reframe",
    category="video/reframe",
    keywords=["reframe", "auto reframe", "crop", "9:16", "vertical", "4:5", "1:1", "square", "follow subject", "smart crop", "shorts", "reels"],
    description="Crop a batch of frames to 9:16, 4:5, 1:1 (or 16:9, 3:4) with a window that follows a subject: pass the SAM 3 or "
                "person-detection masks, one per frame. The window path is smoothed over time (and can be speed-limited) and "
                "stays inside the frame. The crop windows come out as JSON.",
    inputs=[In("image", "Image"), In("fps", "Float", default=24.0, min=0.001, max=1000.0, step=0.01,
                                    description="Frame rate, for the smoothing time."), *shared_inputs()],
    outputs=[Out("image", "Image"), Out("windows", "String", label="crop windows (JSON)")],
    device="cpu",
)
def reframe_images(ctx: g.Context, *, image, fps, aspect, subject=None, zoom, smoothing, max_speed, follow, threshold, height) -> dict:
    out, info = reframe(ctx, rgb_of(image), fps, aspect=aspect, subject=subject, zoom=zoom, smoothing=smoothing,
                        max_speed=max_speed, follow=follow, threshold=threshold, height=height)
    return {"image": g.ImageValue(out), "windows": info_text(info)}


@g.node(
    id="ReframeVideo",
    version="1.0",
    title="Reframe (video)",
    category="video/reframe",
    keywords=["reframe", "auto reframe", "crop", "9:16", "vertical", "4:5", "1:1", "square", "follow subject", "smart crop", "shorts", "reels"],
    description="Crop a Video to 9:16, 4:5, 1:1 (or 16:9, 3:4) with a window that follows a subject: pass the SAM 3 or "
                "person-detection masks, one per frame. The window path is smoothed over time (and can be speed-limited) and "
                "stays inside the frame. The frame rate and audio are kept. The crop windows come out as JSON.",
    inputs=[In("video", "Video"), *shared_inputs()],
    outputs=[Out("video", "Video"), Out("windows", "String", label="crop windows (JSON)")],
    device="cpu",
)
def reframe_video(ctx: g.Context, *, video, aspect, subject=None, zoom, smoothing, max_speed, follow, threshold, height) -> dict:
    if video.frames is None:
        raise g.UserError("this video is not loaded into memory; load its frames (Load video clip) before reframing it")
    frames = video.frames if video.frames.ndim == 4 else video.frames.unsqueeze(0)
    out, info = reframe(ctx, rgb_of(frames), video.fps, aspect=aspect, subject=subject, zoom=zoom, smoothing=smoothing,
                        max_speed=max_speed, follow=follow, threshold=threshold, height=height)
    return {"video": g.VideoValue(frames=out, fps=video.fps, audio=video.audio, fps_num=video.fps_num, fps_den=video.fps_den),
            "windows": info_text(info)}
