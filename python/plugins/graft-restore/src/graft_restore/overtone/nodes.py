"""Overtone nodes: load the model and restore audio.

Overtone (fakerybakery/overtone, weights mrfakename/overtone, Apache-2.0) restores compressed or band-limited stereo audio (MP3, AAC, Ogg
Vorbis, Opus, low-passed) to 48 kHz in two flow-matching steps, directly on a Mid/Side spectrogram: no vocoder. The authors call it
experimental; it can leave audible artefacts.
"""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit import audio as dsp
from graft_core.toolkit.sampling import unread_settings
from graft_restore.overtone import loaders, spectral

MODEL = "Model<overtone>"
CATEGORY = "restore/audio"

g.arch_spec(loaders.ARCH, "Overtone")
g.category_label(CATEGORY, "Audio")
g.model_rule("diffusion_model", arch=loaders.ARCH, subtype="base", description="Overtone base (30.8M, dual-scale)",
             tensors=[{"name": "down_low.weight"}, {"name": "freq_pos", "shape": [1, 68, 1, -1]}, {"name": "blocks.0.attn_f.qkv.weight"},
                      {"name": "t_embedder.mlp.0.weight"}])
g.model_rule("diffusion_model", arch=loaders.ARCH, subtype="small", description="Overtone small (18.7M, 32 bands)",
             tensors=[{"name": "down3.weight"}, {"name": "freq_pos", "shape": [1, 32, 1, -1]}, {"name": "blocks.0.attn_f.qkv.weight"},
                      {"name": "t_embedder.mlp.0.weight"}])
_REPO, _REV = "mrfakename/overtone", "f6ae5200978ede7c4ed02b84cbb1ddc78d3a1806"
_LICENSE = {"name": "apache-2.0", "url": "https://huggingface.co/mrfakename/overtone"}
for _id, _title, _stem, _size, _sha, _jsize in (
        ("overtone-base", "Overtone base (audio restoration)", "overtone-base", 61580836, "bddbe8fb925fbce7f14025acc6b1fee1a866a19a753e3f6aa68e6af3ffba0ad2", 217),
        ("overtone-small", "Overtone small (audio restoration)", "overtone-small", 37409328, "12c62966d6925814f508f0ab0eb66b6f1628d52904ca43ab1020c7b4dc87b76b", 166)):
    g.declare_model(id=_id, title=_title, kind="diffusion_model", arch=loaders.ARCH, license=_LICENSE,
                    huggingface={"repo": _REPO, "revision": _REV, "patterns": [f"{_stem}.safetensors", f"{_stem}.json"]},
                    files=[{"path": f"{_stem}.safetensors", "size": _size, "sha256": _sha}])


@g.node(
    id="LoadOvertoneModel",
    version="1.0",
    title="Load Overtone model",
    category="loaders/restore",
    keywords=["overtone", "audio restoration", "bandwidth extension", "mp3 repair", "codec repair", "load diffusion model", "UNETLoader"],
    description="Read an Overtone model: base (30.8M) or small (18.7M), told apart by the file. The release's JSON beside the file "
                "(overtone-base.json) is read when it is there and must belong to it. auto computes in float32, as the release does.",
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", loaders.ARCH)),
        In("dtype", "String", default="auto", choices=["auto", *loaders.DTYPES], advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("model", MODEL)],
    device="cpu",
    cache="memory",
)
def load_overtone_model(ctx: g.Context, *, file, dtype, residency: str = "auto") -> dict:
    path = Path(ctx.resolve_model(file))
    descriptor = g.with_residency(loaders.describe(path, ref=file, dtype=dtype), residency)
    c = descriptor["config"]
    ctx.log.info("%s: Overtone %s, %d blocks of width %d, compute %s", path.name, c["arch"], c["depth"], c["dim"], descriptor["dtype"])
    return {"model": g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=loaders.ARCH)}


def _stereo_48k(item: torch.Tensor, rate: int) -> torch.Tensor:
    """One clip `[channels, samples]` at any rate as 48 kHz stereo in -1..1 (mono on both sides; more than two channels: the first two)."""
    return dsp.resample(dsp.to_stereo(item.float()), rate, spectral.SAMPLE_RATE).clamp(-1.0, 1.0)


@g.node(
    id="OvertoneRestoreAudio",
    version="1.0",
    title="Overtone restore audio",
    category=CATEGORY,
    keywords=["overtone", "audio restoration", "bandwidth extension", "mp3", "upsample audio", "super resolution audio", "repair", "enhance"],
    description="Restore compressed or band-limited audio (MP3, AAC, Ogg Vorbis, Opus, low-passed) to 48 kHz stereo of the same length: "
                "mono is copied to both sides, other rates are resampled first. Steps 1 to 8 (the release's 2 is the default; more is not "
                "better by itself). Audio longer than 2.7 s goes through in overlapping chunks. Experimental: the authors warn of audible "
                "artefacts.",
    inputs=[
        In("model", MODEL), In("audio", "Audio"),
        In("steps", "Int", default=2, min=1, max=8, description="Flow steps per chunk; each is one pass of the network."),
        In("seed", "Seed", default=g.seed("fixed", 42), widget=g.w.seed()),
    ],
    outputs=[Out("audio", "Audio")],
    device="gpu", models=["model"], chain=True,
    cache="disk",
)
def overtone_restore_audio(ctx: g.Context, *, model, audio, steps, seed) -> dict:
    unread_settings(ctx, model)
    wave = audio.waveform
    if wave.ndim == 2:
        wave = wave.unsqueeze(0)
    if wave.ndim != 3 or wave.shape[-1] < 1:
        raise g.UserError(f"audio must be [batch, channels, samples] with at least one sample, got {tuple(audio.waveform.shape)}")
    clips = [_stereo_48k(item.detach().cpu(), int(audio.sample_rate)) for item in wave]
    chunks = sum(len(spectral.windows(c.shape[-1])[2]) if c.shape[-1] >= spectral.MIN_SAMPLES else 1 for c in clips)
    entry = ctx.models.materialize(model)
    done = 0
    out = []
    with ctx.models.use(entry):
        net = entry.module
        for clip in clips:
            def on_chunk(index: int, total: int) -> None:
                ctx.check_cancelled()
                ctx.progress(done + index + 1, chunks, "Overtone")

            out.append(spectral.enhance(net, clip, steps=int(steps), seed=int(seed), noise=lambda s, shape: ctx.noise(s, shape), on_chunk=on_chunk).clamp(-1.0, 1.0))
            done += len(spectral.windows(clip.shape[-1])[2]) if clip.shape[-1] >= spectral.MIN_SAMPLES else 1
    ctx.log.info("Overtone: %d clip(s), %d chunks, %d steps", len(out), chunks, int(steps))
    return {"audio": g.AudioValue(waveform=torch.stack(out).contiguous(), sample_rate=spectral.SAMPLE_RATE)}
