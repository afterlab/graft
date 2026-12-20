"""Scene cuts: reads a video piece by piece, so its length does not matter, and shows what it found while it reads."""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out
from graft_core.toolkit.video import open_video

PIECE = 32  # frames read at a time


@g.node(
    id="SceneCuts",
    version="1.0",
    title="Scene cuts",
    category="examples/video",
    description="The first picture of every scene of a video, when it starts and the first second of its sound. Reads a video of any length.",
    inputs=[
        In("video", "Video"),
        In("give", "String", default="pictures", choices=["pictures", "pictures and sound"], description="What to collect of each scene."),
        In("threshold", "Float", default=0.15, min=0.01, max=1.0, step=0.01, widget=g.w.slider(),
           description="How much of the picture has to change from one frame to the next for a new scene."),
    ],
    outputs=[
        Out("pictures", "Image"),
        Out("times", "String", description="The start of each scene in seconds, one per line."),
        Out("sound", "Audio", when={"give": "pictures and sound"}),
    ],
    device="cpu",
)
def scene_cuts(ctx: g.Context, *, video: g.VideoValue, give: str, threshold: float) -> dict:
    pictures, times, sounds = [], [], []
    with open_video(video, ctx) as clip:
        if give != "pictures" and not clip.has_audio:
            raise g.UserError("this video has no sound: set Give to pictures")
        last = None  # the frame before the piece
        for start in range(0, clip.frame_count, PIECE):
            frames = clip.frames(start, start + PIECE)
            before = torch.cat([frames[:1] if last is None else last, frames[:-1]])
            change = (frames - before).abs().mean(dim=(1, 2, 3))
            for i in range(len(frames)):
                if start + i > 0 and change[i] <= threshold:
                    continue
                at = start + i
                pictures.append(frames[i : i + 1].clone())  # a copy, so that the piece can go
                times.append(f"{at / clip.fps:.1f} s\n")
                # What is ready shows on the node at once. The whole still goes out at the end.
                ctx.stream("pictures", g.ImageValue(pictures[-1]))
                ctx.stream("times", times[-1])
                if give != "pictures":
                    sounds.append(clip.audio(at, at + round(clip.fps)))
                    ctx.stream("sound", sounds[-1])
            last = frames[-1:].clone()
            ctx.progress(start + len(frames), clip.frame_count, "read")
            ctx.check_cancelled()
    out = {"pictures": g.ImageValue(torch.cat(pictures)), "times": "".join(times)}
    if sounds:
        out["sound"] = g.AudioValue(torch.cat([s.waveform for s in sounds], dim=-1), sounds[0].sample_rate)
    return out
