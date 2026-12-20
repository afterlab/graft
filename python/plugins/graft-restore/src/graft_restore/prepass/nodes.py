"""Restoration pre-pass nodes: Deinterlace, TemporalDenoise, Deflicker, Stabilize and DetectCropBars (all ffmpeg filters)."""

from __future__ import annotations

import re
import tempfile

import graft as g
import torch
from graft import In, Out

from graft_restore.prepass import ffmpeg as ff

CATEGORY = "restore/prepass"


def _frames(value, name: str = "frames") -> torch.Tensor:
    t = value.tensor if isinstance(value, g.ImageValue) else value
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.ndim != 4 or t.shape[-1] < 3 or t.numel() == 0:
        raise g.UserError(f"{name} must be a batch of images [frames, height, width, 3], got {tuple(t.shape)}")
    return t[..., :3].float()


@g.node(
    id="Deinterlace",
    version="1.0",
    title="Deinterlace",
    category=CATEGORY,
    keywords=["deinterlace", "yadif", "bwdif", "interlaced", "combing", "telecine"],
    description="Remove interlacing combs from frames (ffmpeg yadif or bwdif). `double_rate` outputs one frame per field "
                "(twice the frames and twice the fps, smoother motion); otherwise one frame per input frame. "
                "`parity` is the field order; auto reads it from the frame, which on decoded images means top field first.",
    inputs=[
        In("frames", "Image"),
        In("fps", "Float", label="FPS", default=25.0, min=0.01, max=1000.0, description="The frame rate of the footage; passed through (doubled with double_rate)."),
        In("method", "String", default="bwdif", choices=["bwdif", "yadif"], description="bwdif is sharper, yadif a little faster."),
        In("double_rate", "Bool", default=False, description="One output frame per field."),
        In("parity", "String", default="auto", choices=["auto", "tff", "bff"]),
        In("only_interlaced", "Bool", default=False, advanced=True, description="Leave frames that are not flagged interlaced alone (decoded images carry no flag, so this usually changes nothing)."),
    ],
    outputs=[Out("frames", "Image"), Out("fps", "Float", label="FPS")],
    device="cpu",
)
def deinterlace(ctx: g.Context, *, frames, fps, method, double_rate, parity, only_interlaced) -> dict:
    src = _frames(frames)
    vf = f"{method}=mode={'send_field' if double_rate else 'send_frame'}:parity={parity}:deint={'interlaced' if only_interlaced else 'all'}"
    out = ff.filter_frames(ctx, src, vf, what=method)
    return {"frames": g.ImageValue(out), "fps": float(fps) * (2.0 if double_rate else 1.0)}


@g.node(
    id="TemporalDenoise",
    version="1.0",
    title="Denoise (video)",
    category=CATEGORY,
    keywords=["denoise", "hqdn3d", "nlmeans", "atadenoise", "grain", "noise reduction"],
    description="Reduce grain and sensor noise before restoration (ffmpeg). hqdn3d is fast spatio-temporal, atadenoise averages "
                "neighbouring frames and keeps still areas clean, nlmeans is the slow, best-preserving choice. `strength` 0..1 scales each "
                "filter's own parameters; 0 returns the frames unchanged. Temporal methods work on a batch of consecutive frames.",
    inputs=[
        In("frames", "Image"),
        In("method", "String", default="hqdn3d", choices=["hqdn3d", "atadenoise", "nlmeans"]),
        In("strength", "Float", default=0.4, min=0.0, max=1.0, step=0.01, widget=g.w.slider(), description="0 (unchanged) to 1 (heavy grain)."),
    ],
    outputs=[Out("frames", "Image")],
    device="cpu",
)
def temporal_denoise(ctx: g.Context, *, frames, method, strength) -> dict:
    src = _frames(frames)
    s = float(strength)
    if s <= 0.0:
        return {"frames": g.ImageValue(src)}
    if method == "hqdn3d":
        luma, chroma = 20.0 * s, 15.0 * s  # 1.0 is for heavy grain (about 25 levels of 255), 0.4 for ordinary film grain
        vf = f"hqdn3d={luma:.3f}:{chroma:.3f}:{luma * 1.5:.3f}:{chroma * 1.5:.3f}"
    elif method == "atadenoise":
        thr = 0.02 + 0.28 * s  # per-pixel difference above which a frame is not averaged in
        vf = f"atadenoise=0a={thr:.4f}:0b={thr * 2:.4f}:1a={thr:.4f}:1b={thr * 2:.4f}:2a={thr:.4f}:2b={thr * 2:.4f}:s=9"
    else:
        vf = f"nlmeans=s={max(1.0, 14.0 * s):.3f}:p=7:r=15"  # s is about half the noise in levels of 255
    return {"frames": g.ImageValue(ff.filter_frames(ctx, src, vf, what=method))}


# Averages of the brightness of the frames in a window: the level each frame is pulled to.
_MEANS = {
    "am": lambda b: b.mean(),
    "gm": lambda b: b.clamp_min(1e-6).log().mean().exp(),
    "hm": lambda b: 1.0 / (1.0 / b.clamp_min(1e-6)).mean(),
    "qm": lambda b: b.pow(2).mean().sqrt(),
    "cm": lambda b: b.pow(3).mean().pow(1.0 / 3.0),
    "pm": lambda b: b.pow(5).mean().pow(0.2),
    "median": lambda b: b.median(),
}


@g.node(
    id="Deflicker",
    version="1.0",
    title="Deflicker",
    category=CATEGORY,
    keywords=["deflicker", "flicker", "brightness pumping", "old film", "timelapse"],
    description="Even out frame-to-frame brightness flicker. Each frame's mean brightness is pulled to the average over the `window` "
                "frames around it (the frame itself in the middle; fewer at the ends, and a batch shorter than the window uses all of it) "
                "by multiplying the frame. Random flicker shrinks with the square root of the window; a window longer than the "
                "brightness changes the footage really has (a fade, a light going on) smooths those too.",
    inputs=[
        In("frames", "Image"),
        In("window", "Int", default=15, min=2, max=129, step=1, description="Frames averaged (2-129)."),
        In("mode", "String", default="am", choices=list(_MEANS),
           description="Averaging used for the target: am arithmetic, gm geometric, hm harmonic, qm quadratic, cm cubic, pm power mean (exponent 5, leans to the brighter frames), median."),
    ],
    outputs=[Out("frames", "Image")],
    device="cpu",
)
def deflicker(ctx: g.Context, *, frames, window, mode) -> dict:
    src = _frames(frames)
    n = src.shape[0]
    bright = (src[..., 0] * 0.2126 + src[..., 1] * 0.7152 + src[..., 2] * 0.0722).flatten(1).mean(dim=1).double()
    mean, win = _MEANS[mode], max(2, int(window))
    target = torch.stack([mean(bright[max(0, i - win // 2):i + (win + 1) // 2]) for i in range(n)])
    gain = (target / bright.clamp_min(1e-6)).clamp(0.2, 5.0).float()
    return {"frames": g.ImageValue((src * gain.view(n, 1, 1, 1)).clamp(0.0, 1.0))}


@g.node(
    id="Stabilize",
    version="1.0",
    title="Stabilize",
    category=CATEGORY,
    keywords=["stabilize", "stabilise", "vidstab", "deshake", "shaky", "camera shake", "steadicam"],
    description="Remove camera shake from a batch of consecutive frames. Uses ffmpeg's two-pass vidstab when the build has it "
                "(best), otherwise the simpler deshake filter. `smoothing` is how many frames each side the camera path is averaged over; "
                "`zoom` crops in by that percent to hide the moving borders (negative zooms out and leaves them as black). "
                "Needs at least a few frames to do anything.",
    inputs=[
        In("frames", "Image"),
        In("smoothing", "Int", default=10, min=1, max=100, step=1),
        In("shakiness", "Int", default=5, min=1, max=10, step=1, description="How shaky the footage is (vidstab detection)."),
        In("zoom", "Float", default=0.0, min=-20.0, max=50.0, step=0.5, description="Percent."),
    ],
    outputs=[Out("frames", "Image")],
    device="cpu",
)
def stabilize(ctx: g.Context, *, frames, smoothing, shakiness, zoom) -> dict:
    src = _frames(frames)
    if src.shape[0] < 3:
        return {"frames": g.ImageValue(src)}
    if not (ff.has_filter("vidstabdetect") and ff.has_filter("vidstabtransform")):
        ctx.log.info("this ffmpeg has no vidstab; using deshake")
        out = ff.filter_frames(ctx, src, "deshake=edge=mirror:rx=32:ry=32:contrast=20", what="deshake")
        return {"frames": g.ImageValue(out)}
    with tempfile.TemporaryDirectory(prefix="graft-stab-", ignore_cleanup_errors=True) as tmp:  # relative file names keep filter escaping out of it
        ff.run_discard(ctx, src, f"format=rgb24,vidstabdetect=shakiness={int(shakiness)}:accuracy=9:result=t.trf", what="vidstab analysis", cwd=tmp)
        vf = f"format=rgb24,vidstabtransform=input=t.trf:smoothing={int(smoothing)}:zoom={float(zoom):.2f}:optzoom=0:interpol=bicubic"
        out = ff.filter_frames(ctx, src, vf, what="vidstab", cwd=tmp)
    return {"frames": g.ImageValue(out)}


_CROP = re.compile(r"crop=(-?\d+):(-?\d+):(\d+):(\d+)")


@g.node(
    id="DetectCropBars",
    version="1.0",
    title="Detect crop bars",
    category=CATEGORY,
    keywords=["cropdetect", "letterbox", "black bars", "pillarbox", "auto crop", "remove borders"],
    description="Find black bars (letterbox or pillarbox) around the footage (ffmpeg cropdetect) and crop them off. The box is the "
                "union of what every frame needs, so bars that vary never cut picture. Also outputs the box, so it can be reused. "
                "With crop off, frames pass through unchanged.",
    inputs=[
        In("frames", "Image"),
        In("limit", "Float", default=0.1, min=0.0, max=1.0, step=0.01, description="Brightness (0..1) at or below which a pixel counts as black."),
        In("round", "Int", default=2, min=1, max=64, step=1, description="Round the box to a multiple of this (2 keeps video encoders happy)."),
        In("crop", "Bool", default=True),
    ],
    outputs=[Out("frames", "Image"), Out("x", "Int"), Out("y", "Int"), Out("width", "Int"), Out("height", "Int")],
    device="cpu",
)
def detect_crop_bars(ctx: g.Context, *, frames, limit, round, crop) -> dict:  # noqa: A002 - the input is called round
    src = _frames(frames)
    _, h, w, _ = src.shape
    log = ff.run_discard(ctx, src, f"cropdetect=limit={float(limit):.4f}:round={int(round)}:reset=0", what="cropdetect")
    found = _CROP.findall(log)
    if found:
        cw, ch, cx, cy = (int(v) for v in found[-1])  # reset=0 makes the last line the box over all frames
    else:
        cw, ch, cx, cy = w, h, 0, 0
    cw, ch = max(1, min(cw, w)), max(1, min(ch, h))
    cx, cy = max(0, min(cx, w - cw)), max(0, min(cy, h - ch))
    out = src[:, cy:cy + ch, cx:cx + cw, :].contiguous() if crop else src
    ctx.log.info("crop box %dx%d at %d,%d of %dx%d", cw, ch, cx, cy, w, h)
    return {"frames": g.ImageValue(out), "x": cx, "y": cy, "width": cw, "height": ch}
