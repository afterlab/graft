"""Video to video by partial denoise: VideoToVideoLatent prepares a clip (frame rate, range, size, frames rule) and encodes
it with the family's video VAE; the Sampler then starts from that latent at a denoise below 1 (the clip's motion and layout
survive, the prompt restyles it). Wan, HunyuanVideo and LTX use the same two nodes: a joint audio-video family (LTX) also
gets a zero audio part, to be generated (set the video part's denoise with Audio-video part sampling and leave the
Sampler's at 1).
"""

from __future__ import annotations

import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.family.latent import seconds_to_latents
from graft_core.family.registry import find_family
from graft_core.video import frames as vf
from graft_core.video.nodes import _clip, _fps, _frames_of, _vae_layout, resample_indexes, vae_encode_video

FITS = ["crop", "stretch"]


def fit_frames(frames: torch.Tensor, width: int, height: int, fit: str) -> torch.Tensor:
    """`[F, H, W, 3]` frames at width x height: `crop` scales to cover and cuts the centre, `stretch` ignores the aspect."""
    h, w = int(frames.shape[1]), int(frames.shape[2])
    if (h, w) == (height, width):
        return frames
    x = frames.permute(0, 3, 1, 2)
    if fit == "crop":
        s = max(width / w, height / h)
        nh, nw = max(height, round(h * s)), max(width, round(w * s))
        x = F.interpolate(x, size=(nh, nw), mode="bicubic", antialias=True, align_corners=False)
        top, left = (nh - height) // 2, (nw - width) // 2
        x = x[..., top:top + height, left:left + width]
    else:
        x = F.interpolate(x, size=(height, width), mode="bicubic", antialias=True, align_corners=False)
    return x.clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous()


@g.node(
    id="VideoToVideoLatent",
    version="1.0",
    title="Video to video latent",
    category="latent/vae",
    keywords=["video to video", "v2v", "restyle video", "vid2vid", "video denoise", "video img2img"],
    description="Prepare a clip for video to video and encode it with a video VAE: set its frame rate, take a range of "
                "frames, fit it to a size (centre crop or stretch), cut it to the family's frames rule, then encode. Feed "
                "the latent to the Sampler at a denoise below 1 (about 0.5 to 0.7): the clip's motion and layout stay, the "
                "prompt changes the look. A joint audio-video family (LTX) gets a zero audio part to generate; set the "
                "video part's denoise with Audio-video part sampling and leave the Sampler's at 1. Outputs the "
                "prepared clip too.",
    type_params={"A": g.arch()},
    inputs=[
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("video", "Video"),
        In("width", "Int", default=0, min=0, max=8192, step=16, description="0 = the clip's width."),
        In("height", "Int", default=0, min=0, max=8192, step=16, description="0 = the clip's height."),
        In("fit", "String", default="crop", choices=FITS, description="How a clip of another shape fills the size."),
        In("fps", "Float", label="FPS", default=0.0, min=0.0, max=1000.0, step=0.001,
           description="0 = the clip's rate; else frames are dropped or repeated to this rate (the duration stays)."),
        In("start_frame", "Int", default=0, min=0, max=1000000, description="First frame taken (after the frame rate change)."),
        In("max_frames", "Int", default=0, min=0, max=100000, description="0 = to the end; cut down to the frames rule either way."),
        In("tiled", "Bool", default=False, widget=g.w.toggle(), description="Encode in overlapping spatial tiles."),
        In("tile_size", "Int", default=512, min=128, max=4096, step=32, advanced=True, description="Tile side in pixels."),
        In("temporal_chunk", "Int", default=0, min=0, max=1024, advanced=True,
           description="Latent frames per time chunk after the first (VAEs that chunk in time); 0 = the VAE's own choice."),
    ],
    outputs=[Out("latent", "Latent<A>"), Out("video", "Video"), Out("frames", "Int")],
    device="gpu",
    models=["vae"],
)
def video_to_video_latent(ctx: g.Context, *, vae: g.ModelHandle, video: g.VideoValue, width: int, height: int, fit: str,
                          fps: float, start_frame: int, max_frames: int, tiled: bool, tile_size: int,
                          temporal_chunk: int) -> dict:
    if fit not in FITS:
        raise g.UserError(f"fit must be one of {FITS}, got {fit!r}")
    frames = _frames_of(video)
    rate = _fps(video)
    if fps > 0 and abs(fps - rate) > 1e-6:
        frames = frames.index_select(0, torch.tensor(resample_indexes(frames.shape[0], rate, float(fps))))
        rate = float(fps)
    if start_frame >= frames.shape[0]:
        raise g.UserError(f"start_frame {start_frame} is past the end of the clip ({frames.shape[0]} frames)")
    frames = frames[int(start_frame):]
    if max_frames > 0:
        frames = frames[:int(max_frames)]
    layout = _vae_layout(vae)
    mult = layout.pixel_multiple if layout is not None else int(vae.descriptor.get("spatial") or 8)
    h = (int(height) or int(frames.shape[1])) // mult * mult
    w = (int(width) or int(frames.shape[2])) // mult * mult
    if h < mult or w < mult:
        raise g.UserError(f"the size {w}x{h} is smaller than the VAE's {mult}-pixel step")
    keep = vf.valid_frames(layout, int(frames.shape[0]), "down") if layout is not None else int(frames.shape[0])
    if keep > frames.shape[0] or keep < 1:
        raise g.UserError(f"the range has {frames.shape[0]} frames; this family needs at least {keep}")
    frames = fit_frames(frames[:keep], w, h, fit)
    audio = video.audio if rate == _fps(video) and start_frame == 0 else None
    clip = _clip(frames, rate, audio, video)
    out = vae_encode_video(ctx, vae=vae, video=clip, tiled=tiled, tile_size=tile_size, temporal_chunk=temporal_chunk)
    latent: g.LatentValue = out["latent"]
    latent.fps = rate
    family = find_family(vae.arch)
    full = family.layout(vae.arch) if family is not None else None
    if full is not None and full.kind == "av" and full.parts:
        vname = next(n for n, p in full.parts.items() if p.kind == "video")
        aname = next((n for n, p in full.parts.items() if p.kind == "audio"), None)
        if aname is not None:
            apart = full.parts[aname]
            shape = (latent.samples.shape[0], apart.channels, seconds_to_latents(apart, frames.shape[0] / rate))
            parts = {n: (latent.samples if n == vname else torch.zeros(shape)) for n in full.parts}
            latent = g.LatentValue(samples=parts[next(iter(parts))], arch=vae.arch, parts=parts, fps=rate,
                                   sample_rate=apart.sample_rate or full.sample_rate)
    ctx.log.info("video to video: %d frames at %dx%d, %.3f fps", frames.shape[0], w, h, rate)
    return {"latent": latent, "video": clip, "frames": int(frames.shape[0])}
