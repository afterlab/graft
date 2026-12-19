"""Write [channels, samples] float audio as 24-bit FLAC with tags (the lossless intermediate for encoding and the viewer)."""

from __future__ import annotations

import graft as g
import numpy as np
import torch

from graft_media import ffmpeg as ff


def write(ctx: g.Context, x: torch.Tensor, rate: int, *, tags: dict[str, str] | None = None) -> g.FileValue:
    """Encode [channels, samples] as 24-bit FLAC in the temp folder and hand it on as a file value."""
    if x.ndim != 2 or x.shape[0] < 1:
        raise g.UserError(f"audio must be [channels, samples], got {tuple(x.shape)}")
    if x.shape[0] > 8:
        raise g.UserError(f"FLAC holds at most 8 channels, this audio has {x.shape[0]}")
    path = ctx.temp_path(".flac")
    meta_args = [a for k, v in (tags or {}).items() if v for a in ("-metadata", f"{k}={v}")]
    layout = ["-channel_layout", {1: "mono", 2: "stereo"}[x.shape[0]]] if x.shape[0] <= 2 else []
    argv = [ff.find("ffmpeg"), *ff.BASE, "-y", "-f", "f32le", "-ar", str(int(rate)), "-ac", str(x.shape[0]), *layout, "-i", "pipe:0",
            "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", *meta_args, "-f", "flac", ff.url(path)]
    data = x.detach().float().cpu().contiguous().T.contiguous().numpy().astype("<f4").tobytes()
    try:
        with ff.Proc(argv, stdin=True, ctx=ctx) as proc:
            step = 1 << 20
            for i in range(0, len(data), step):
                if not proc.write(memoryview(data)[i:i + step]):
                    break
            proc.close_stdin()
            proc.finish("writing the audio", ctx)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return ctx.emit_file(path, "audio/flac", meta=ff.file_meta(ff.probe(path, ctx), "audio/flac"))
