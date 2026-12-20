"""Joint audio-video latent nodes: SplitAVLatent, JoinAVLatent, EmptyAVLatent and AVPartSampling.

A joint latent (layout kind "av", e.g. MiniMax H3) is a `LatentValue` whose `parts` hold one tensor per part in the
family's order ("video" `[B, C, T, h, w]`, "audio" `[B, C, L]`); `samples` is the first (main) part and
`part_masks` the per-part noise masks. The Sampler runs such a latent as a `graft_core.sampling.joint.Joint`.
"""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_core.family.latent import frames_to_latents, latents_to_frames, seconds_to_latents, shape_for
from graft_core.family.registry import families, find_family
from graft_core.sampling import settings

AV_ARCHS = [f.arch for f in families() if f.layout().kind in ("av", "audio")]


def _layout(arch: str):
    family = find_family(arch)
    if family is None:
        raise g.UserError(f"no model family is registered for the {arch} architecture")
    return family.layout(arch)


def _av_layout(arch: str):
    layout = _layout(arch)
    if layout.kind != "av" or not layout.parts:
        raise g.UserError(f"a {arch} latent is not a joint audio-video latent (its kind is {layout.kind})")
    return layout


def _two_parts(layout, arch: str) -> tuple[str, str]:
    names = list(layout.parts)
    video = next((n for n in names if layout.parts[n].kind == "video"), None)
    audio = next((n for n in names if layout.parts[n].kind == "audio"), None)
    if video is None or audio is None or len(names) != 2:
        raise g.Unsupported(f"{arch} latents have the parts {names}; these nodes take one video and one audio part")
    return video, audio


@g.node(
    id="SplitAVLatent",
    version="1.0",
    title="Split audio-video latent",
    category="latent/av",
    keywords=["separate av latent", "LTXVSeparateAVLatent", "video and audio latent", "split latent"],
    description="The video part and the audio part of a joint audio-video latent, each with its noise mask (for the VAE "
                "decoders, or to edit one part and join them again).",
    type_params={"A": g.arch()},
    inputs=[In("latent", "Latent<A>")],
    outputs=[Out("video", "Latent<A>"), Out("audio", "Latent<A>")],
    device="cpu",
)
def split_av_latent(ctx: g.Context, *, latent: g.LatentValue) -> dict:
    if not latent.parts:
        raise g.UserError("this latent has no parts: it is not a joint audio-video latent")
    video, audio = _two_parts(_av_layout(latent.arch), latent.arch)
    if video not in latent.parts or audio not in latent.parts:
        raise g.UserError(f"this latent has the parts {list(latent.parts)}, a {latent.arch} latent has {video} and {audio}")
    masks = dict(latent.part_masks or {})
    if latent.noise_mask is not None and next(iter(latent.parts)) == video:
        masks.setdefault(video, latent.noise_mask)
    return {
        "video": g.LatentValue(samples=latent.parts[video], arch=latent.arch, noise_mask=masks.get(video), batch_index=latent.batch_index,
                               fps=latent.fps),
        "audio": g.LatentValue(samples=latent.parts[audio], arch=latent.arch, noise_mask=masks.get(audio), batch_index=latent.batch_index,
                               sample_rate=latent.sample_rate),
    }


@g.node(
    id="JoinAVLatent",
    version="1.1",
    title="Join audio-video latent",
    category="latent/av",
    keywords=["concat av latent", "LTXVConcatAVLatent", "combine video and audio latent", "join latent"],
    description="One joint latent from a video latent and an audio latent of the same model family (their noise masks "
                "become the parts' masks). A part whose mask is all 0 is kept as it is while the other is generated.",
    type_params={"A": g.arch(), "B": g.arch()},
    inputs=[In("video", "Latent<A>"), In("audio", "Latent<B>")],
    outputs=[Out("latent", "Latent<A>")],
    device="cpu",
)
def join_av_latent(ctx: g.Context, *, video: g.LatentValue, audio: g.LatentValue) -> dict:
    arch = video.arch
    layout = _av_layout(arch)
    vname, aname = _two_parts(layout, arch)
    v, a = video.samples, audio.samples
    for name, t, part in ((vname, v, layout.parts[vname]), (aname, a, layout.parts[aname])):
        rank = {"video": 5, "audio": 3}[part.kind]
        if t.ndim != rank or t.shape[1] != part.channels:
            raise g.UserError(f"the {name} part of a {arch} latent is [B, {part.channels}, ...] of rank {rank}, got {tuple(t.shape)}")
    if v.shape[0] != a.shape[0]:
        raise g.UserError(f"the video and audio latents have different batch sizes ({v.shape[0]} and {a.shape[0]})")
    masks = {n: l.noise_mask for n, l in ((vname, video), (aname, audio)) if l.noise_mask is not None}
    parts = {n: (v if n == vname else a) for n in layout.parts}
    main = next(iter(parts))
    return {"latent": g.LatentValue(samples=parts[main], arch=arch, noise_mask=masks.get(main), batch_index=video.batch_index, parts=parts,
                                    part_masks=masks or None, fps=video.fps, sample_rate=audio.sample_rate or layout.parts[aname].sample_rate)}


@g.node(
    id="EmptyAVLatent",
    version="1.0",
    title="Empty audio-video latent",
    category="latent/empty",
    keywords=["EmptyLTXVLatentVideo", "empty av latent", "text to video with sound", "blank audio latent"],
    description="A zero latent for a joint audio-video family (video of `frames` at `fps`, with audio of the same "
                "length) or for an audio family (`seconds`). The family's latent layout sets the sizes.",
    type_params={"A": g.arch(from_input="arch")},
    inputs=[
        In("arch", "String", default=AV_ARCHS[0] if AV_ARCHS else "h3", choices=AV_ARCHS or ["h3"], const_only=True),
        In("width", "Int", default=768, min=32, max=8192, step=32),
        In("height", "Int", default=512, min=32, max=8192, step=32),
        In("frames", "Int", default=97, min=1, max=4096, description="Pixel frames (the family's frame rule rounds them)."),
        In("fps", "Float", default=24.0, min=1.0, max=240.0, step=0.01, description="The audio lasts frames / fps seconds."),
        In("seconds", "Float", default=5.0, min=0.01, max=3600.0, step=0.01, advanced=True, description="Audio families only."),
        In("batch", "Int", default=1, min=1, max=64),
    ],
    outputs=[Out("latent", "Latent<A>")],
    device="cpu",
)
def empty_av_latent(ctx: g.Context, *, arch: str, width: int, height: int, frames: int, fps: float, seconds: float, batch: int) -> dict:
    layout = _layout(arch)
    if layout.kind == "audio":
        shape = shape_for(layout, batch=batch, seconds=float(seconds))
        return {"latent": g.LatentValue(samples=torch.zeros(shape), arch=arch, sample_rate=layout.sample_rate)}
    vname, aname = _two_parts(_av_layout(arch), arch)
    vpart, apart = layout.parts[vname], layout.parts[aname]
    if width % vpart.pixel_multiple or height % vpart.pixel_multiple:
        raise g.UserError(f"{arch} video needs sides that are multiples of {vpart.pixel_multiple}, got {width}x{height}")
    cells = frames_to_latents(vpart, frames)
    dur = max(frames, latents_to_frames(vpart, cells)) / float(fps)  # the sound covers the frames a family rounds up to
    shapes = {vname: shape_for(vpart, batch=batch, width=width, height=height, frames=frames),
              aname: (batch, apart.channels, seconds_to_latents(apart, dur))}
    parts = {n: torch.zeros(shapes[n]) for n in layout.parts}
    main = next(iter(parts))
    ctx.log.info("%s: %d frames -> %d latent frames (%d frames), %.3f s of audio -> %d audio latents", arch, frames, cells,
                 latents_to_frames(vpart, cells), dur, shapes[aname][-1])
    return {"latent": g.LatentValue(samples=parts[main], arch=arch, parts=parts, fps=float(fps),
                                    sample_rate=apart.sample_rate or layout.sample_rate)}


@g.node(
    id="AVPartSampling",
    version="1.0",
    title="Audio-video part sampling",
    category="sampling/advanced",
    keywords=["per part denoise", "audio only", "video only", "keep video regenerate audio", "part shift"],
    description="Sampling settings for one part of a joint audio-video model: its denoise (times the Sampler's; 0 keeps "
                "the part as it is while the other part is generated) and, when above 0, its sigma shift. Changes the "
                "descriptor only.",
    type_params={"A": g.arch()},
    inputs=[
        In("model", "Model<A>"),
        In("part", "String", default="audio", choices=["video", "audio"]),
        In("denoise", "Float", default=1.0, min=0.0, max=1.0, step=0.01),
        In("shift", "Float", default=0.0, min=0.0, max=100.0, step=0.01, advanced=True,
           description="The part's sigma shift s (0 = the family's)."),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    models=["model"],
)
def av_part_sampling(ctx: g.Context, *, model, part: str, denoise: float, shift: float) -> dict:
    layout = _av_layout(model.arch)
    if part not in layout.parts:
        raise g.UserError(f"a {model.arch} model has the parts {list(layout.parts)}, not {part!r}")
    descriptor = dict(model.descriptor)
    sampling = dict(descriptor.get("sampling") or {})
    per_part = {k: dict(v) for k, v in (sampling.get("per_part") or {}).items()}
    block = per_part.get(part, {})
    block["denoise"] = float(denoise)
    if float(shift) > 0.0:
        block["shift"] = {"mode": "shift", "shift": float(shift)}
    per_part[part] = block
    sampling["per_part"] = per_part
    descriptor["sampling"] = sampling
    descriptor = settings.note(descriptor, f"part_sampling.{part}", "Audio-video part sampling", block)
    return {"model": g.ModelHandle(descriptor=descriptor, key=model.key, arch=model.arch)}
