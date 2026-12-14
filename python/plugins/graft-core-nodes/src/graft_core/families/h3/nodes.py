"""MiniMax H3 (video with sound) nodes: LoadMiniMaxH3 (the transformer), TextEncodeMiniMaxH3 (T2VA prompt),
TextEncodeMiniMaxH3Keyframes (FL2VA: first and/or last keyframe from Frame guide nodes) and EmptyMiniMaxH3Latent (the joint
latent). The text encoder is LoadTextEncoder (family h3), the VAEs LoadVAE (the H3 video VAE and the audio VAE); sampling,
LoRA and the decodes are the shared nodes (Sampler, Load LoRA, Split audio-video latent, VAE decode, VAE decode audio)."""

from __future__ import annotations

from typing import Any

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_core.conditioning import references
from graft_core.families.h3 import config as C
from graft_core.families.h3 import loaders  # noqa: F401  (registers the model loader)
from graft_core.families.h3.adapter import TAGS_KEY
from graft_core.families.h3.inspect import NotH3, inspect
from graft_core.families.h3.text import TEXT_TAG, encode_prompt
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.loading.state_dict import WeightsFormatError
from graft_core.video.guides import KIND as GUIDES_KIND

ARCH = "h3"
TITLE = "MiniMax H3"
MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8_e4m3fn": 1, "fp8_e5m2": 1, "int8": 1}
GUIDES_TY = f"Opaque<{GUIDES_KIND}>"
_LONG = ("768p x 15 s is about 108k rows in one attention sequence: minutes per step on one card; try 448x256 or 640x384 and "
         "5 s first.")


def _nbytes(path, info, weight_dtype: str) -> int:
    size = path.stat().st_size
    if weight_dtype == "auto" or info.gguf or info.quant:
        return size
    return int(size * _BYTES[weight_dtype] / _BYTES.get(info.storage, 2))


@g.node(
    id="LoadMiniMaxH3",
    version="1.0",
    title="Load MiniMax H3 model",
    category="loaders/diffusion-model",
    keywords=["UNETLoader", "minimax", "h3", "t2va", "fl2va", "video with sound", "text to video", "diffusion model loader"],
    description="Load a MiniMax H3 transformer (video with sound, the T2VA / FL2VA checkpoint) from a single file: bf16, int8 / fp8 "
                "and the other quantised formats stay as stored, GGUF stays GGUF. It is guidance-distilled: one pass per step, "
                "CFG 1, no negative prompt; the video samples on a sigma shift of 12 and the sound on 3 in the same run (scheduler "
                "simple, euler; 8 steps by default, 4 or 8 with a turbo LoRA; lcm gives the re-noising update some few-step LoRAs "
                "were trained with). Use with Load text encoder (the MiniMax H3 Qwen3-VL-32B file), Load VAE (the H3 video VAE and "
                "the H3 audio VAE) and Empty MiniMax H3 latent. " + _LONG,
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ARCH)),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the plain linear weights (auto: as the file; quantised and GGUF files stay as stored). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_minimax_h3(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    if weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"weight_dtype must be one of {WEIGHT_DTYPES}, memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = inspect(path)
    except (NotH3, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    nbytes = _nbytes(path, info, weight_dtype)
    desc = component(loaders.LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=ARCH,
                     nbytes=nbytes, compute_dtype="bf16", weight_dtype=weight_dtype, storage=info.storage, memory_mode=memory_mode)
    desc = g.with_residency(desc, residency)
    cfg = info.config
    ctx.log.info("transformer %s: %s, %d blocks, width %d, audio rows %d wide, %s timestep modulation, file storage %s%s, about %.2f GB",
                 name, TITLE, cfg.layers, cfg.hidden, cfg.audio_dim, "pruned (table)" if cfg.pruned else "full", info.storage,
                 f" ({info.quant})" if info.quant else "", nbytes / 1e9)
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="TextEncodeMiniMaxH3",
    version="1.0",
    title="Text encode (MiniMax H3)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "prompt", "minimax", "h3", "qwen3-vl", "video prompt", "t2va"],
    description="Encode a prompt for MiniMax H3 (video with sound) with its Qwen3-VL-32B encoder: the text as written, no chat "
                "template, read at layer 50. H3 is guidance-distilled: there is no negative prompt. Describe the sound in the "
                "prompt too.",
    inputs=[
        In("clip", "Clip<h3>", label="CLIP"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
    ],
    outputs=[Out("conditioning", "Conditioning<h3>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
def text_encode_minimax_h3(ctx: g.Context, *, clip: g.ModelHandle, text: str) -> dict:
    return {"conditioning": encode_prompt(ctx, clip, text, "h3")}


@g.node(
    id="EmptyMiniMaxH3Latent",
    version="1.0",
    title="Empty MiniMax H3 latent",
    category="latent/empty",
    keywords=["EmptyLatentVideo", "empty latent", "video with sound", "canvas", "minimax", "h3", "t2va"],
    description="The joint latent MiniMax H3 generates: video at 24 fps (frames rounded up to 17n+5, 5n+2 latent frames) and stereo "
                "32 kHz sound of the same length (40 audio latents per second). The release generates 5 to 15 s with a short edge "
                "of 768 and at most 768x1344 (1344x768 is its 16:9 canvas); shorter clips run too (unconfirmed quality). " + _LONG,
    inputs=[
        In("width", "Int", default=1344, min=32, max=4096, step=32),
        In("height", "Int", default=768, min=32, max=4096, step=32),
        In("frames", "Int", default=124, min=C.MIN_FRAMES, max=C.MAX_FRAMES, description="At 24 fps; rounded up to 17n+5 (124 = 5.2 s)."),
        In("batch", "Int", default=1, min=1, max=16),
    ],
    outputs=[Out("latent", "Latent<h3>"), Out("frames", "Int")],
    device="cpu",
)
def empty_minimax_h3_latent(ctx: g.Context, *, width: int, height: int, frames: int, batch: int) -> dict:
    if width % C.CANVAS_MULTIPLE or height % C.CANVAS_MULTIPLE:
        raise g.UserError(f"MiniMax H3 video sides are multiples of {C.CANVAS_MULTIPLE}, got {width}x{height}")
    n = C.align_frames(frames)
    if n > C.MAX_FRAMES:
        raise g.UserError(f"MiniMax H3 generates at most {C.MAX_FRAMES} frames ({C.MAX_FRAMES / C.FPS:.2f} s at 24 fps), got {frames} (-> {n})")
    if n != frames:
        ctx.log.info("MiniMax H3: %d frames rounded up to %d (17n+5)", frames, n)
    seconds = n / C.FPS
    if seconds < C.MIN_SECONDS:
        ctx.log.warning("MiniMax H3 was released for 5 to 15 s; %.2f s is shorter (it runs, the quality is unconfirmed)", seconds)
    if min(width, height) > C.CANVAS_SHORT_EDGE or width * height > C.CANVAS_MAX_PIXELS:
        ctx.log.warning("%dx%d is above the release's canvas (short edge 768, at most 768x1344)", width, height)
    rows = C.tokens(n, width, height)
    if rows > 60000:
        ctx.log.warning("MiniMax H3: about %dk rows in one sequence; expect minutes per step", rows // 1000)
    video = torch.zeros(int(batch), C.LATENT_CHANNELS, C.latent_frames(n), height // C.SPATIAL, width // C.SPATIAL)
    audio = torch.zeros(int(batch), C.STEREO * C.AUDIO_CHANNELS, C.audio_latents(n))
    ctx.log.info("MiniMax H3 latent: %dx%d, %d frames (%.2f s) -> %d latent frames, %d audio latents per channel", width, height, n, seconds,
                 video.shape[2], audio.shape[-1])
    return {"latent": g.LatentValue(samples=video, arch=ARCH, parts={"video": video, "audio": audio}, fps=float(C.FPS), sample_rate=32000),
            "frames": int(n)}


def _uint8(pixels: torch.Tensor) -> Any:
    from PIL import Image

    arr = (pixels[..., :3].float().clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
    return Image.fromarray(arr)


def keyframes_of(guides: Any, frames: int) -> list[tuple[str, Any]]:
    """(anchor, PIL picture) of the keyframe guides: frame 0 is the first keyframe, the clip's last frame the last one."""
    from graft_core.video.guides import _layout, resolve

    found: dict[str, Any] = {}
    for n, m in enumerate(resolve(guides, frames, _layout(ARCH))):
        if m.role != "keyframe":
            raise g.UserError(f"frame guide {n + 1} is a {m.role} guide; MiniMax H3 FL2VA takes keyframes (references are Ref2VA's)")
        anchor = "first" if m.frame == 0 else "last" if m.frame == frames - 1 else None
        if anchor is None:
            raise g.UserError(f"frame guide {n + 1} is at frame {m.frame}; MiniMax H3 keyframes are the first (0) or the last (-1) frame")
        if anchor in found:
            raise g.UserError(f"two {anchor} keyframes; MiniMax H3 takes one first and one last")
        found[anchor] = _uint8(m.pixels[0])
    if not found:
        raise g.UserError("no keyframe guides: add a Frame guide at frame 0 and/or -1")
    return [(a, found[a]) for a in ("first", "last") if a in found]


@g.node(
    id="TextEncodeMiniMaxH3Keyframes",
    version="1.0",
    title="Text encode with keyframes (MiniMax H3 FL2VA)",
    category="conditioning/text-encode",
    keywords=["first last frame", "flf2v", "fl2va", "image to video", "keyframe", "start frame", "end frame", "minimax", "h3"],
    description="Encode a MiniMax H3 first/last-frame request (FL2VA): the keyframes come from Frame guide nodes with role keyframe "
                "at frame 0 (first) and/or -1 (last). Each keyframe is put on the latent's canvas (the first stretched, the last "
                "cover-cropped), read by the Qwen3-VL encoder (a vision block after its label '<Picture i>: ', before the prompt) "
                "and by the video VAE as one latent frame the whole run is anchored to. Refer to them as Picture 1 / Picture 2 in "
                "the prompt if you like; describe the motion and the sound.",
    inputs=[
        In("clip", "Clip<h3>", label="CLIP"),
        In("vae", "Vae<h3>", label="Video VAE", requires=["encoder"]),
        In("latent", "Latent<h3>", description="The latent to sample (its size and frame count place the keyframes)."),
        In("guides", GUIDES_TY, label="Frame guides"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
    ],
    outputs=[Out("conditioning", "Conditioning<h3>")],
    device="gpu",
    models=["clip", "vae"],
    chain=True,
    cache="disk",
)
def text_encode_minimax_h3_keyframes(ctx: g.Context, *, clip: g.ModelHandle, vae: g.ModelHandle, latent: g.LatentValue, guides: Any,
                                     text: str) -> dict:
    from graft_core.families.h3 import video_vae
    from graft_core.families.h3.text import encode_keyframes
    from graft_core.text.vision.resize import h3_keyframes

    if not text.strip():
        raise g.UserError("the prompt is empty: describe the clip between the keyframes (motion and sound)")
    if vae.descriptor.get("vae") != video_vae.VAE_ID:
        raise g.UserError("the VAE input takes the MiniMax H3 video VAE")
    video = (latent.parts or {}).get("video", latent.samples)
    if video.ndim != 5:
        raise g.UserError(f"MiniMax H3 keyframes need the joint latent (Empty MiniMax H3 latent), got {tuple(video.shape)}")
    h, w = int(video.shape[-2]) * C.SPATIAL, int(video.shape[-1]) * C.SPATIAL
    lat_frames = int(video.shape[2])
    frames = (lat_frames - 2) // C.LATENTS_PER_CHUNK * C.FRAMES_PER_CHUNK + C.LATENTS_PER_CHUNK
    keys = keyframes_of(guides, frames)
    pictures, _h, _w = h3_keyframes([pic for _a, pic in keys], h, w)
    emb, tags = encode_keyframes(ctx, clip, text, pictures)
    entry = ctx.models.materialize(vae)
    lats = []
    with ctx.models.use(entry):
        for pic in pictures:
            pixels = torch.from_numpy(np.asarray(pic, dtype=np.float32) / 255.0).permute(2, 0, 1)[None, :, None]
            lats.append(video_vae.encode_condition(entry.module, pixels, check=ctx.check_cancelled).float().cpu())
    cond = g.ConditioningValue(arch=ARCH, entries=[g.CondEntry(cross_attn=emb[None], extras={"tokens": int(emb.shape[0]), "text_tag": TEXT_TAG,
                                                                                            TAGS_KEY: tags})])
    for (anchor, _pic), lat in zip(keys, lats):
        cond = references.add(cond, lat, desc=f"keyframe {anchor}")
    ctx.log.info("MiniMax H3 FL2VA: %s keyframe(s) on %dx%d, %d tokens (%d in vision blocks)", " + ".join(a for a, _ in keys), w, h,
                 emb.shape[0], int((tags == 0).sum()))
    return {"conditioning": cond}
