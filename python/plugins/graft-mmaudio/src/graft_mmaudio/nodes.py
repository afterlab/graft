"""The MMAudio node: sound for a video clip, from its frames and a text prompt."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit.audio import fit_audio
from graft_mmaudio import downloads as _downloads  # noqa: F401  (the files Graft offers to download)
from graft_mmaudio import pipeline as pl

PRECISIONS = ["auto", "bf16", "fp16", "fp32"]

g.model_rule("mmaudio", arch="mmaudio_16k", description="MMAudio flow transformer (16 kHz, 20-channel latent)",
             tensors=[{"name": "latent_mean", "shape": [1, 1, 20]}, {"name": "audio_input_proj.0.weight", "shape": [-1, -1, -1]},
                      {"name": "sync_pos_emb", "shape": [1, 1, 8, -1]}, {"name": "empty_clip_feat", "shape": [1, -1]}])
g.model_rule("mmaudio", arch="mmaudio_44k", description="MMAudio flow transformer (44.1 kHz, 40-channel latent)",
             tensors=[{"name": "latent_mean", "shape": [1, 1, 40]}, {"name": "audio_input_proj.0.weight", "shape": [-1, -1, -1]},
                      {"name": "sync_pos_emb", "shape": [1, 1, 8, -1]}, {"name": "empty_clip_feat", "shape": [1, -1]}])


def _device(ctx: g.Context) -> torch.device:
    return torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")


def _dtype(precision: str, device: torch.device) -> torch.dtype:
    if precision == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]


@g.node(
    id="MMAudio",
    version="1.1",
    title="MMAudio (sound for video)",
    category="audio/video",
    keywords=["mmaudio", "foley", "video to audio", "sound effects", "add sound", "synchronised audio", "sound for video"],
    description="Make a soundtrack for a video clip that follows what happens on screen, guided by a text prompt. The clip is "
                "read at 8 frames per second by CLIP (what is shown) and at 25 by a Synchformer (when things happen); the "
                "model writes up to 8 seconds of mono audio (16 kHz or 44.1 kHz, as the chosen model is). The video output is "
                "the input clip with the new audio under it, replacing any audio it had; the audio output is the sound alone. "
                "The model file needs its four companion files in the same folder (audio VAE, vocoder, Synchformer, DFN5B CLIP). "
                "Runs offline; every file is read without running pickled code.",
    inputs=[
        In("video", "Video"),
        In("model", "ModelFile<mmaudio>", widget=g.w.model("mmaudio")),
        In("prompt", "String", default="", widget=g.w.text(), description="What the sound should be, e.g. \"footsteps on gravel\". May be empty."),
        In("negative_prompt", "String", default="", advanced=True, description="What the sound should not be; empty uses the model's own empty text."),
        In("duration", "Float", default=0.0, min=0.0, max=pl.MAX_DURATION, step=0.1, advanced=True,
           description="Seconds of the clip to sound, from its start; 0 uses the clip's length up to 8 s (what the models were trained on)."),
        In("steps", "Int", default=25, min=1, max=100, description="Euler steps."),
        In("cfg", "Float", default=4.5, min=1.0, max=20.0, step=0.1, description="Guidance strength."),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed()),
        In("dtype", "String", default="auto", choices=PRECISIONS, widget=g.w.select(), advanced=True,
           description="auto: bf16 on a GPU, fp32 on the CPU. The audio decoders always run in fp32.", was=["precision"]),
        g.residency_input(),
    ],
    outputs=[Out("video", "Video"), Out("audio", "Audio")],
    device="gpu", models=["model"],
    cache="memory",
)
def mmaudio(ctx: g.Context, *, video, model, prompt, negative_prompt, duration, steps, cfg, seed, dtype, residency: str = "auto") -> dict:
    from graft_mmaudio import load
    from graft_mmaudio.clip.tokenizer import SimpleTokenizer

    if video.frames is None:
        raise g.UserError("this video is not loaded into memory; load its frames first (Load video)")
    frames = video.frames.float()
    if frames.ndim != 4 or frames.shape[-1] < 3:
        raise g.UserError(f"video frames must be [frames, height, width, 3], got {tuple(frames.shape)}")
    frames = frames[..., :3]
    fps = video.fps_num / video.fps_den if video.fps_num and video.fps_den else float(video.fps)
    available = frames.shape[0] / fps
    if duration > 0:
        if duration > available + 1e-6:
            raise g.UserError(f"duration {duration:g} s is longer than the clip ({available:.2f} s)")
        seconds = float(duration)
    else:
        seconds = min(available, pl.MAX_DURATION)
    if seconds < pl.MIN_DURATION:
        raise g.UserError(f"MMAudio needs at least {pl.MIN_DURATION:g} s of video, got {seconds:.2f} s")

    path = Path(model.path)
    device = _device(ctx)
    dtype = _dtype(dtype, device)
    key = f"graft.mmaudio:{model.sha256 or path}:{dtype}"
    entry = ctx.models.get(key, arch="mmaudio", label=model.name or path.name, load=lambda: load.load_bundle(path, dtype),
                           residency=residency)
    bundle = entry.module
    variant = bundle.variant
    seq = pl.sequence(variant.seq, seconds)
    ctx.log.info("%s (%s): %.2f s, %d CLIP frames, %d Synchformer frames", model.name or path.name, variant.name, seconds,
                 seq.clip_seq_len, int(seq.duration * seq.sync_frame_rate))
    clip_x = pl.clip_input(frames, fps, seq)
    sync_x = pl.sync_input(frames, fps, seq)
    with ctx.models.use(entry, device=device):
        net = bundle.net
        net.update_seq_lengths(seq.latent_seq_len, seq.clip_seq_len, seq.sync_seq_len)
        clip_f = pl.encode_clip(bundle.clip, clip_x.to(device, dtype)).to(dtype)
        sync_f = pl.encode_sync(bundle.sync, sync_x.to(device, dtype), seq).to(dtype)
        tok = SimpleTokenizer()
        text_f = pl.encode_text(bundle.clip, tok, prompt).to(dtype)
        neg_f = pl.encode_text(bundle.clip, tok, negative_prompt).to(dtype) if negative_prompt.strip() else None
        ctx.check_cancelled()
        cond = net.preprocess_conditions(clip_f, sync_f, text_f)
        empty = net.get_empty_conditions(1, negative_text_features=neg_f)
        latent = pl.sample(net, cond, empty, seed=int(seed), steps=int(steps), cfg=float(cfg), dtype=dtype, device=device,
                           cancel=ctx.check_cancelled, progress=lambda i, n: ctx.progress(i, n, "sample"))
        wave = pl.decode(bundle.vae, bundle.vocoder, latent, int(seconds * variant.seq.sampling_rate)).cpu()
    audio = g.AudioValue(waveform=wave.unsqueeze(0).contiguous(), sample_rate=int(variant.seq.sampling_rate))
    out = g.VideoValue(frames=video.frames, fps=video.fps, audio=fit_audio(audio, frames.shape[0], fps),
                       fps_num=video.fps_num, fps_den=video.fps_den)
    return {"video": out, "audio": audio}
