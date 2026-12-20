"""LTX-2.5 nodes: the model and text-encoder loaders, the prompt encoder, frame and reference conditions, LTX-2 guidance and the
latent upscaler. The VAEs register themselves in the VAE registry on import, so Load VAE, VAE encode / decode and the audio
twins serve them; the joint latent comes from Empty audio-video latent (arch ltx2) and samples with the shared Sampler."""

from __future__ import annotations

import functools
import os
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit.descriptors import component, file_identity, handle
from graft_core.toolkit.weights import estimate_bytes, storage_dtype, WeightsFormatError, is_gguf
from graft_core.toolkit.sampling import unread_settings, with_hook
from graft_core.toolkit.text import encode_with, load_text_encoder, schedulable
from graft_core.toolkit.video import find_ffmpeg, FRAME_GUIDES, FrameGuides, map_guides, register_guide_mapper, with_samples

from graft_ltx import dfr as _dfr
from graft_ltx import downloads as _downloads  # noqa: F401  (the files Graft offers to download)
from graft_ltx import duration as _duration
from graft_ltx import family as _family
from graft_ltx import guidance as _guidance
from graft_ltx import lora as _lora  # noqa: F401  (registers the IC-LoRA side-input reader)
from graft_ltx import text as _text
from graft_ltx.audio import model as _audio_vae  # noqa: F401  (registers the audio VAE)
from graft_ltx.dit.adapter import AUDIO, GUIDES
from graft_ltx.dit.network import UnsupportedTransformer, inspect_transformer
from graft_ltx.loaders import LOADER
from graft_ltx.upscale import model as _up
from graft_ltx.vae import model as _video_vae
from graft_ltx.vae.layout import ARCH

_Z = [-1, 128, 3, 3, 3]
g.model_rule("vae", arch=ARCH, capabilities=["encoder"], description="LTX-2.5 video VAE",
             tensors=[{"name": "encoder.conv_in.conv.weight", "shape": [-1, 48, 3, 3, 3]},
                      {"name": "decoder.conv_in.conv.weight", "shape": [-1, 128, 3, 3, 3]},
                      {"name": "per_channel_statistics.mean-of-means", "shape": [128]}])
g.model_rule("vae", arch=ARCH, subtype="diffusion_decoder", capabilities=["encoder"], description="LTX-2.5 video VAE (diffusion decoder)",
             tensors=[{"name": "encoder.conv_in.conv.weight", "shape": [-1, 48, 3, 3, 3]},
                      {"name": "decoder.det_stages.0.0.attn.qkv.weight", "shape": [-1, -1]},
                      {"name": "decoder.diff_blocks.0.attn.qkv.weight", "shape": [-1, -1]}])
g.model_rule("vae", arch=ARCH, capabilities=["encoder"], description="LTX-2.5 audio VAE with vocoder",
             tensors=[{"name": "audio_vae.encoder.conv_in.conv.weight", "shape": [-1, 2, 3, 3]},
                      {"name": "vocoder.vocoder.conv_pre.weight", "shape": [-1, 128, 7]},
                      {"name": "vocoder.bwe_generator.conv_pre.weight", "shape": [-1, 128, 7]}])
g.model_rule("latent_upscaler", arch=ARCH, description="LTX-2.5 latent upscaler",
             tensors=[{"name": "initial_conv.weight", "shape": [-1, 128, 3, 3, 3]},
                      {"name": "final_conv.weight", "shape": [128, -1, 3, 3, 3]}])
g.model_rule("model_patch", arch=ARCH, prefixes=list(_duration.PREFIXES), description="LTX-2.5 duration head",
             tensors=[{"name": "video_modality_emb", "shape": [-1]}, {"name": "video_input_proj.weight", "shape": [-1, -1]},
                      {"name": "audio_input_proj.weight", "shape": [-1, -1]}])
g.model_rule("diffusion_model", arch=ARCH, prefixes=["model.diffusion_model.", "diffusion_model."],
             description="LTX-2.x audio-video transformer",
             tensors=[{"name": "audio_patchify_proj.weight", "shape": [-1, 128]}, {"name": "patchify_proj.weight", "shape": [-1, 128]}])
for _suffix in ("lora_A", "lora_down"):
    g.model_rule("lora", arch=ARCH, prefixes=["diffusion_model.", "transformer.", "base_model.model."], description="LTX-2.x LoRA",
                 tensors=[{"name": f"transformer_blocks.0.attn1.to_q.{_suffix}.weight", "shape": [-1, 4096]}])
g.model_rule("lora", arch=ARCH, description="LTX-2.x LoRA (kohya names)",
             tensors=[{"name": "lora_unet_transformer_blocks_0_attn1_to_q.lora_down.weight", "shape": [-1, 4096]}])

MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
TE_MODES = ["auto", "gpu", "stream", "cpu"]


def _variant(name: str, asked: str) -> str:
    if asked != "auto":
        return asked
    low = name.lower()
    return "distilled" if "distill" in low else "dev"


@g.node(
    id="LoadLTXModel",
    version="1.0",
    title="Load LTX-2.5 model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "ltx", "ltx-2", "ltx 2.5", "ltxv", "video model", "audio video model", "LTXVModelLoader", "load diffusion model",
        "diffusion model loader", "load unet", "unet",
    ],
    description="Load an LTX-2.5 audio-video transformer (22B, distilled or dev) from a single file: GGUF, fp8 or bf16 safetensors, kept "
                "in the file's format. The text connectors in the file run with it. The distilled file samples 8 steps at CFG 1 on its "
                "saved schedule; dev about 30 steps at CFG 3 with LTX guidance and a negative prompt. variant auto reads 'distilled' "
                "in the file name.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", "ltx2")),
        In("variant", "String", default="auto", choices=["auto", *_family.VARIANTS],
           description="distilled: the 8 saved sigmas; dev: the token-count shift (sampling defaults only, same network)."),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the linear weights (auto: as the file; GGUF files stay quantised). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_ltx_model(ctx: g.Context, *, file: g.ModelFileRef, variant: str, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    if weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES or variant not in ("auto", *_family.VARIANTS):
        raise g.UserError(f"variant must be auto, distilled or dev, weight_dtype one of {WEIGHT_DTYPES} and memory_mode one of "
                          f"{MEMORY_MODES}; got {variant!r} / {weight_dtype!r} / {memory_mode!r}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = inspect_transformer(path)
    except (UnsupportedTransformer, WeightsFormatError, ValueError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    if info.version not in ("2.5", "2.3"):
        ctx.log.warning("%s: an LTX-%s transformer; this pack is built for LTX-2.5 (2.3 shares the layout)", name, info.version)
    if is_gguf(path) and weight_dtype != "auto":
        ctx.log.info("%s is GGUF: weight_dtype %s does not apply, its blocks stay quantised", name, weight_dtype)
    var = _variant(name, variant)
    nbytes = estimate_bytes(path, storage_dtype(weight_dtype))
    desc = component(LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=ARCH,
                     nbytes=nbytes, sampling=_family.sampling_block(var), compute_dtype="bf16", weight_dtype=weight_dtype,
                     memory_mode=memory_mode, storage=info.storage, variant=var, options={"ltx_version": info.version})
    desc = g.with_residency(desc, residency)
    cfg = info.config
    ctx.log.info("transformer %s: LTX-%s %s (%d blocks, video %d / audio %d wide, text %d, connectors %s), file storage %s, held as %s, "
                 "about %.2f GB, memory mode %s", name, info.version, var, cfg["num_layers"], cfg["num_attention_heads"] * cfg["attention_head_dim"],
                 cfg["audio_num_attention_heads"] * cfg["audio_attention_head_dim"], info.text_width,
                 "+".join(f"{k} {v['num_layers']}" for k, v in info.connector.items()) or "none", info.storage, weight_dtype, nbytes / 1e9,
                 memory_mode)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="LoadLTXTextEncoder",
    version="1.1",
    title="Load LTX-2.5 text encoder",
    category="loaders/text-encoders",
    keywords=["CLIPLoader", "LTXVGemmaCLIPModelLoader", "gemma 4", "gemma4", "ltx text encoder", "gemma 3"],
    description="Load the Gemma 4 12B text encoder of LTX-2.5 (the single file with LTX's text projection; bf16, fp8 or int8 layouts). "
                "All 48 blocks are built (the conditioning reads every hidden state); the vision and audio towers are never loaded. "
                "device stream runs it block by block from the memory-mapped file (no RAM copy of the 26 GB file), gpu casts it to the "
                "storage asked.",
    inputs=[
        In("file", "ModelFile<text_encoder>", widget=g.w.model("text_encoder", "gemma4u_12b")),
        In("weight_dtype", "String", default="auto", choices=["auto", "bf16", "fp16", "fp8_e4m3fn"], advanced=True,
           description="Storage of the linear weights (auto: as the file; fp8_e4m3fn halves a bf16 file). Compute is bf16.", was=["storage"]),
        In("device", "String", default="auto", choices=TE_MODES, advanced=True,
           description="auto follows the worker's memory mode; stream runs it block by block; cpu is very slow."),
        g.residency_input(),
    ],
    outputs=[Out("clip", "Clip<ltx2>", label="Text encoder")],
    device="cpu",
    cache="memory",
)
def load_ltx_text_encoder(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, device: str, residency: str = "auto") -> dict:
    layers = _text.STATES - 1
    return {"clip": load_text_encoder(ctx, file, arch=ARCH, layers=layers, weight_dtype=weight_dtype, device=device, residency=residency,
                                      expect=("gemma4_unified", "gemma3"))}


def _projection(ctx: g.Context, path: Path):
    from graft_core.toolkit.weights import read_header

    key = f"graft.ltx.text_projection:{path}:{path.stat().st_mtime_ns}"
    shapes = _text.projection_shapes(read_header(path)[0])
    size = 2 * shapes[0] * (shapes[1] + shapes[2]) if shapes else 2 * 188160 * (4096 + 2048)
    return ctx.models.get(key, arch=ARCH, label=f"{path.name} (text projection)", bytes_hint=size,
                          load=lambda: _text.load_projection(path))


@g.node(
    id="TextEncodeLTX",
    version="1.1",
    title="Text encode (LTX-2.5)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "ltx prompt", "LTXVConditioning", "gemma prompt", "video prompt", "negative prompt"],
    description="Encode a prompt for LTX-2.5 with its Gemma text encoder: the prompt after the BOS token, left-padded to 1024 tokens, all "
                "49 hidden states normalised per token and projected once for the video and once for the audio stream (the projection "
                "in the text-encoder file). Describe the picture and the sound together; fps is the clip's (the model times "
                "its positions in seconds). A negative prompt (dev) is a second encode.",
    inputs=[
        In("clip", "Clip<ltx2>", label="Text encoder"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("fps", "Float", default=24.0, min=1.0, max=120.0, step=0.01,
           description="Frames per second of the clip (24, 25, 30 or 60 as trained); the audio length follows frames / fps.", was=["frame_rate"]),
    ],
    outputs=[Out("conditioning", "Conditioning<ltx2>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
@schedulable("text", switches=False)
def text_encode_ltx(ctx: g.Context, *, clip: g.ModelHandle, text: str, fps: float = 24.0) -> dict:
    from graft_core.toolkit.images import compute_device

    out = encode_with(ctx, clip, _text.RECIPE, [text])
    stacked = out.embeds if isinstance(out.embeds, torch.Tensor) else torch.stack(list(out.embeds))
    mask = out.mask if out.mask is not None else torch.ones(stacked.shape[0], stacked.shape[2], dtype=torch.bool)
    real = int(mask[0].sum())
    if real >= mask.shape[1]:
        ctx.log.warning("the prompt fills all %d tokens and was cut off", mask.shape[1])
    entry = _projection(ctx, Path(clip.descriptor["path"]))
    with ctx.models.use(entry, device=compute_device(ctx)):
        video, audio = _text.project(entry.module, stacked, mask, device=compute_device(ctx))
    ctx.log.info("LTX prompt: %d of %d tokens, %d hidden states -> video %s, audio %s", real, mask.shape[1], stacked.shape[1],
                 tuple(video.shape), tuple(audio.shape))
    cond = g.CondEntry(cross_attn=video.to(torch.bfloat16).cpu(),
                       extras={AUDIO: audio.to(torch.bfloat16).cpu(), "attention_mask": mask[:1].cpu(), "frame_rate": float(fps)})
    return {"conditioning": g.ConditioningValue(arch=ARCH, entries=[cond])}


@g.node(
    id="EmptyLTXLatent",
    version="1.0",
    title="Empty LTX-2.5 latent",
    category="latent/empty",
    keywords=["EmptyLTXVLatentVideo", "EmptyAVLatent", "ltx latent", "text to video with sound", "video with audio"],
    description="A zero audio-video latent for LTX-2.5: video of `frames` (8n+1, rounded down) at width x height (multiples of 32), "
                "with audio of the same length (25 audio latents per second). Give the Sampler this latent; Split audio-video "
                "latent separates the parts for the two VAE decodes.",
    inputs=[
        In("width", "Int", default=768, min=32, max=8192, step=32),
        In("height", "Int", default=512, min=32, max=8192, step=32),
        In("frames", "Int", default=121, min=1, max=4096, description="Pixel frames (8n+1: 9, 17, ..., 121, ...)."),
        In("fps", "Float", default=24.0, min=1.0, max=120.0, step=0.01, description="The audio lasts frames / fps seconds."),
        In("batch", "Int", default=1, min=1, max=16),
    ],
    outputs=[Out("latent", "Latent<ltx2>")],
    device="cpu",
)
def empty_ltx_latent(ctx: g.Context, *, width: int, height: int, frames: int, fps: float, batch: int = 1) -> dict:
    if width % 32 or height % 32:
        raise g.UserError(f"LTX-2.5 video sides must be multiples of 32, got {width}x{height}")
    frames = _valid_frames(int(frames))
    lf = (frames - 1) // 8 + 1
    audio = max(1, round(frames / float(fps) * _family.AUDIO.audio_rate))
    parts = {"video": torch.zeros(batch, 128, lf, height // 32, width // 32), "audio": torch.zeros(batch, 128, audio)}
    ctx.log.info("LTX latent: %d frames (%d latent) at %dx%d, %.3f s of audio (%d latents)", frames, lf, width, height, frames / fps, audio)
    return {"latent": g.LatentValue(samples=parts["video"], arch=ARCH, parts=parts, fps=float(fps), sample_rate=_family.AUDIO.sample_rate)}


# --- conditions -----------------------------------------------------------------------------------------------------------


def _fit(pixels: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """`[n, H, W, 3]` -> `[n, 3, height, width]`, scaled to cover and centre-cropped."""
    x = pixels[..., :3].permute(0, 3, 1, 2).float()
    h, w = x.shape[-2:]
    s = max(height / h, width / w)
    nh, nw = max(height, round(h * s)), max(width, round(w * s))
    x = torch.nn.functional.interpolate(x, size=(nh, nw), mode="bilinear", antialias=True, align_corners=False)
    top, left = (nh - height) // 2, (nw - width) // 2
    return x[:, :, top : top + height, left : left + width].clamp(0, 1)


_BASE = ["-nostdin", "-hide_banner", "-loglevel", "error"]


def _url(path: Path) -> str:
    """`file:` URL of an absolute path: ffmpeg never takes it for an option or another protocol."""
    return "file:" + os.path.abspath(path)


@functools.lru_cache(maxsize=None)
def _encoders(exe: str) -> frozenset[str]:
    """Names of the encoders this ffmpeg build offers."""
    out = subprocess.run([exe, *_BASE, "-encoders"], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=60).stdout
    return frozenset(parts[1] for line in out.splitlines() if len(parts := line.split()) >= 2 and len(parts[0]) == 6 and parts[0][0] in "VAS")


def _ffmpeg(argv: list[str], what: str, ctx: g.Context) -> None:
    """Run ffmpeg on files only; a cancel kills it, a failure is a user error with ffmpeg's own words."""
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            while True:
                try:
                    code = proc.wait(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    ctx.check_cancelled()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if code != 0:
            err.seek(0)
            text = err.read().decode("utf-8", "replace").strip()
            raise g.UserError(f"{what} failed (exit {code}): {text[-4000:] if text else 'no error output'}")


def _crf(frame: torch.Tensor, crf: int, ctx: g.Context) -> torch.Tensor:
    """One picture `[3, H, W]` through H.264 at `crf` and back (ltx-pipelines' image preprocessing: the model was trained on
    compressed frames). Without an ffmpeg that has libx264 the graph would give another result, so that is an error."""
    way_out = f"picture guides go through H.264 at CRF {crf} first; install an ffmpeg with libx264, or set crf to 0 to use the pictures as they are"
    try:
        exe = find_ffmpeg()
    except g.UserError as err:
        raise g.UserError(f"{way_out} ({err})") from None
    if "libx264" not in _encoders(exe):
        raise g.UserError(f"this ffmpeg has no libx264: {way_out}")
    _, h, w = frame.shape
    even_h, even_w = h + h % 2, w + w % 2  # H.264 at 4:2:0 takes even sides
    size = even_h * even_w * 3
    with tempfile.TemporaryDirectory(prefix="graft-ltx-", ignore_cleanup_errors=True) as tmp:
        raw, packed, back = (Path(tmp) / name for name in ("in.rgb", "picture.h264", "out.rgb"))
        raw.write_bytes((frame.permute(1, 2, 0).clamp(0, 1) * 255 + 0.5).to(torch.uint8).numpy().tobytes())
        _ffmpeg([exe, *_BASE, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", _url(raw), "-vf", f"pad={even_w}:{even_h}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-f", "h264", _url(packed)],
               "compressing a picture guide", ctx)
        _ffmpeg([exe, *_BASE, "-y", "-f", "h264", "-i", _url(packed), "-f", "rawvideo", "-pix_fmt", "rgb24", _url(back)],
               "reading a compressed picture guide", ctx)
        data = back.read_bytes()
    if len(data) < size:
        raise g.UserError(f"ffmpeg gave back an incomplete picture guide ({len(data)} of {size} bytes)")
    picture = torch.frombuffer(bytearray(data[:size]), dtype=torch.uint8).reshape(even_h, even_w, 3)[:h, :w]
    return picture.permute(2, 0, 1).float() / 255.0


def _valid_frames(n: int) -> int:
    return 1 if n < 9 else (n - 1) // 8 * 8 + 1


def _mapper(resolved, layout, frames, *, ctx, vae, width, height, crf, downscale):
    from graft_core.toolkit.family import vae_for

    entry = ctx.models.materialize(vae)
    out = []
    with ctx.models.use(entry):
        for m in resolved:
            kind = "frame" if m.role == "keyframe" else "reference"
            scale = 1 if kind == "frame" else max(1, int(downscale))
            if width % (32 * scale) or height % (32 * scale):
                raise g.UserError(f"control videos at 1/{scale} need a clip size that is a multiple of {32 * scale}, got {width}x{height}")
            pix = m.pixels[: _valid_frames(m.pixels.shape[0])]
            x = _fit(pix, width // scale, height // scale)
            if x.shape[0] == 1 and crf > 0 and kind == "frame":
                x = _crf(x[0], int(crf), ctx).unsqueeze(0)
            lat = vae_for(vae.descriptor).encode(entry.module, x, check=ctx.check_cancelled)
            out.append({"latent": lat.float().cpu(), "frame": int(m.frame), "pixels": int(x.shape[0]), "strength": float(m.strength),
                        "kind": kind, "scale": scale if kind == "reference" else 1})
    return out


register_guide_mapper(ARCH, _mapper)


@g.node(
    id="LTXApplyGuides",
    version="1.1",
    title="LTX frame guides",
    category="conditioning/video",
    keywords=["LTXVImgToVideo", "LTXVAddGuide", "image to video", "first frame", "last frame", "keyframes", "ic-lora", "control video"],
    description="Condition an LTX-2.5 video on frame guides (Frame guide nodes): a keyframe guide at frame 0 replaces the first frames "
                "(image to video), one at a later frame (or -1, the last) is added as a keyframe at that time, each with its "
                "strength; control and reference guides are the in-context (IC-LoRA) videos shown beside the clip, at 1/downscale "
                "of its size (wire the model with its IC-LoRA to take the factor the LoRA records). Single pictures are re-compressed at H.264 CRF 18 first, "
                "as the model was trained (0 skips it). Wire the latent the sampler will take.",
    inputs=[
        In("positive", "Conditioning<ltx2>"),
        In("negative", "Conditioning<ltx2>", optional=True),
        In("vae", "Vae<ltx2>", label="VAE", requires=["encoder"]),
        In("latent", "Latent<ltx2>", description="The latent to sample (its size and frame count place the guides)."),
        In("guides", f"Opaque<{FRAME_GUIDES}>", label="Frame guides"),
        In("crf", "Int", default=18, min=0, max=51, advanced=True, 
           description="H.264 CRF for picture guides (18 for LTX-2.5). Needs an ffmpeg with libx264; 0 uses the pictures as they are."),
        In("downscale", "Int", default=1, min=1, max=8, advanced=True,
           description="Reference / control guides at 1/downscale of the clip's size (the IC-LoRA's reference_downscale_factor). "
                       "The wired model's IC-LoRA wins when it records one."),
        In("model", "Model<ltx2>", optional=True, description="The model with its IC-LoRA: sets the size of control guides."),
    ],
    outputs=[Out("positive", "Conditioning<ltx2>"), Out("negative", "Conditioning<ltx2>")],
    device="gpu",
    models=["vae"],
)
def ltx_apply_guides(ctx: g.Context, *, positive: g.ConditioningValue, vae: g.ModelHandle, latent: g.LatentValue, guides: FrameGuides,
                     negative: g.ConditioningValue | None = None, crf: int = 18, downscale: int = 1,
                     model: g.ModelHandle | None = None) -> dict:
    from graft_ltx.lora import reference_scale

    video = (latent.parts or {}).get("video", latent.samples)
    if video.ndim != 5:
        raise g.UserError(f"LTX frame guides need a video latent [B, 128, F, h, w], got {tuple(video.shape)}")
    f, h, w = video.shape[2:]
    frames = (f - 1) * 8 + 1
    scale = (reference_scale(model.descriptor) if model is not None else None) or int(downscale)
    mapped = map_guides(ARCH, guides, frames, ctx=ctx, vae=vae, width=w * 32, height=h * 32, crf=int(crf), downscale=scale)
    ctx.log.info("LTX guides: %s", ", ".join(f"{m['kind']} at frame {m['frame']} ({m['pixels']} frames, strength {m['strength']:g}"
                                              + (f", 1/{m['scale']} size)" if m["scale"] > 1 else ")") for m in mapped) or "none")

    def add(cond: g.ConditioningValue | None) -> g.ConditioningValue | None:
        if cond is None:
            return None
        entries = [g.CondEntry(cross_attn=e.cross_attn, pooled=e.pooled, extras={**e.extras, GUIDES: [*(e.extras.get(GUIDES) or []), *mapped]})
                   for e in cond.entries]
        return g.ConditioningValue(arch=cond.arch, entries=entries)

    return {"positive": add(positive), "negative": add(negative)}


@g.node(
    id="LTXGuidance",
    version="1.0",
    title="LTX guidance",
    category="sampling/guidance",
    keywords=["LTXVApplySTG", "STG", "spatio-temporal guidance", "modality guidance", "ltx cfg", "audio cfg", "MultimodalGuider"],
    description="LTX-2 guidance for the dev model (the Sampler's CFG is the video's): spatio-temporal guidance (one more pass with "
                "the self-attention of the listed blocks perturbed), modality guidance (one more pass with the audio and video "
                "streams cut apart) and the audio's own CFG. The release defaults: CFG 3, STG 1 at block 28, modality 3, audio CFG 7.",
    type_params={"A": g.arch()},
    inputs=[
        In("model", "Model<A>"),
        In("stg", "Float", default=1.0, min=0.0, max=10.0, step=0.05, description="Video STG scale (0 off)."),
        In("modality", "Float", default=3.0, min=1.0, max=10.0, step=0.05, description="Video modality scale (1 off)."),
        In("audio_cfg", "Float", default=7.0, min=0.0, max=30.0, step=0.1, description="Audio CFG (0: the Sampler's CFG)."),
        In("audio_stg", "Float", default=1.0, min=0.0, max=10.0, step=0.05),
        In("audio_modality", "Float", default=3.0, min=1.0, max=10.0, step=0.05),
        In("stg_blocks", "String", default="28", advanced=True, description="Blocks perturbed by STG, comma separated (0-47)."),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
)
def ltx_guidance(ctx: g.Context, *, model: g.ModelHandle, stg: float, modality: float, audio_cfg: float, audio_stg: float,
                 audio_modality: float, stg_blocks: str = "28") -> dict:
    try:
        blocks = [int(b) for b in str(stg_blocks).replace(";", ",").split(",") if b.strip()]
    except ValueError as err:
        raise g.UserError(f"stg_blocks must be block numbers separated by commas, got {stg_blocks!r}") from err
    desc = with_hook(model.descriptor, _guidance.HOOK, stg=float(stg), modality=float(modality), audio_cfg=float(audio_cfg),
                     audio_stg=float(audio_stg), audio_modality=float(audio_modality), stg_blocks=blocks)
    return {"model": handle({**desc, "key": desc["key"]})}


@g.node(
    id="LTXDuration",
    version="1.1",
    title="LTX duration from the prompt",
    category="conditioning/video",
    keywords=["LTXVDurationPredictor", "duration head", "auto duration", "num_frames", "clip length", "ltx"],
    description="Predict how long the shot a prompt describes should last, with the LTX-2.5 duration head (a small file of "
                "its own): the prompt's text features go through the model's text connectors, the head gives seconds, and "
                "frames is that length at fps, kept within min / max seconds and on the 8n+1 frame grid. Wire frames "
                "into Empty LTX-2.5 latent.",
    inputs=[
        In("model", "Model<ltx2>", description="The LTX-2.5 model (its text connectors are used)."),
        In("positive", "Conditioning<ltx2>", description="The encoded prompt (Text encode (LTX-2.5))."),
        In("duration_head", "ModelFile<model_patch>", label="Duration head", widget=g.w.model("model_patch")),
        In("fps", "Float", default=24.0, min=1.0, max=120.0, step=0.01, was=["frame_rate"]),
        In("min_seconds", "Float", default=1.0, min=0.5, max=120.0, step=0.1),
        In("max_seconds", "Float", default=20.0, min=0.5, max=120.0, step=0.1),
    ],
    outputs=[Out("frames", "Int"), Out("seconds", "Float")],
    device="gpu",
    models=["model", "duration_head"],
)
def ltx_duration(ctx: g.Context, *, model: g.ModelHandle, positive: g.ConditioningValue, duration_head: g.ModelFileRef,
                 fps: float = 24.0, min_seconds: float = 1.0, max_seconds: float = 20.0) -> dict:
    from graft_core.toolkit.images import compute_device
    from graft_core.toolkit.sampling import compute_dtype

    from graft_ltx.dit.adapter import LtxAdapter

    if not positive.entries:
        raise g.UserError("the duration head needs an encoded prompt")
    if max_seconds < min_seconds:
        raise g.UserError(f"max_seconds ({max_seconds:g}) is below min_seconds ({min_seconds:g})")
    from graft_core.toolkit.weights import read_header

    path = Path(ctx.resolve_model(duration_head))
    if not _duration.is_duration_head(read_header(path)[0]):
        raise g.UserError(f"{path.name} is not an LTX-2.5 duration head (no {_duration.MARKER} tensor)")
    head_entry = ctx.models.get(f"graft.ltx.duration:{duration_head.sha256 or path}", arch=ARCH, label=duration_head.name or path.name,
                                bytes_hint=path.stat().st_size * 2, load=lambda: _duration.load(path))
    entry = ctx.models.materialize(model)
    device = compute_device(ctx)
    with ctx.models.use(entry, device=device):
        adapter = LtxAdapter(entry.module, device, dtype=compute_dtype("flow", entry.module, model.descriptor), descriptor=model.descriptor)
        with torch.inference_mode():
            video, audio = adapter.context(positive.entries[0])
            video, audio = video[:1].float(), audio[:1].float()
    with ctx.models.use(head_entry, device=device), torch.inference_mode():
        seconds = float(head_entry.module(video.to(device), audio.to(device))[0])
    frames = _duration.frames_for(seconds, float(fps), float(min_seconds), float(max_seconds))
    note = "" if min_seconds <= seconds <= max_seconds else f" (outside {min_seconds:g}-{max_seconds:g} s, clamped)"
    ctx.log.info("LTX duration: %.2f s%s -> %d frames at %g fps (%.2f s)", seconds, note, frames, fps, frames / fps)
    return {"frames": int(frames), "seconds": seconds}


@g.node(
    id="LTXLatentUpscale",
    version="1.1",
    title="LTX latent upscale",
    category="video/ltx",
    keywords=["LTXVLatentUpsampler", "latent upsampler", "spatial upscale", "temporal upscale", "ltx", "x2", "two stage"],
    description="Double an LTX-2.5 video latent with a latent upscaler: the spatial upscaler doubles height and width (run the "
                "second sampling stage at 2x), the temporal one doubles the frames. The latent is denormalised with the VAE's "
                "statistics, upscaled and normalised again, so give the VAE the latent came from. A joint audio-video latent keeps "
                "its audio part.",
    type_params={"A": g.arch()},
    inputs=[
        In("latent", "Latent<A>"),
        In("upscaler", "ModelFile<latent_upscaler>", widget=g.w.model("latent_upscaler")),
        In("vae", "Vae<A>", label="VAE", description="The LTX-2.5 video VAE (only its latent statistics are used)."),
        g.residency_input(),
    ],
    outputs=[Out("latent", "Latent<A>")],
    device="gpu",
    models=["vae", "upscaler"],
)
def ltx_latent_upscale(ctx: g.Context, *, latent: g.LatentValue, upscaler: g.ModelFileRef, vae: g.ModelHandle, residency: str = "auto") -> dict:
    from graft_core.toolkit.images import compute_device

    joint = latent.parts is not None and "video" in latent.parts
    samples = latent.parts["video"] if joint else latent.samples
    if samples.ndim == 4:
        samples = samples.unsqueeze(2)
    if samples.ndim != 5 or samples.shape[1] != 128:
        raise g.UserError(f"the LTX latent upscaler takes a video latent [B, 128, F, H, W], got {tuple(samples.shape)}")
    entry = _upscaler(ctx, upscaler, residency)
    mean, std = _vae_stats(ctx, vae)
    device = compute_device(ctx)
    with ctx.models.use(entry, device=device):
        out = upscale_latent(entry.module, samples, mean, std).cpu()
    ctx.log.info("LTX latent upscale: %s -> %s", tuple(samples.shape), tuple(out.shape))
    temporal = getattr(entry.module, "temporal", False)
    fps = latent.fps * 2 if temporal and latent.fps else latent.fps
    if joint and temporal:
        raise g.UserError("the temporal upscaler doubles the frames, so the audio no longer matches: split the latent first")
    if latent.noise_mask is not None or "video" in (latent.part_masks or {}):
        ctx.log.info("the picture's noise mask ends here: the next pass works on the whole picture")
    return {"latent": with_samples(latent, out, noise_mask=None, fps=fps)}


def _load(path: Path):
    return _up.load(str(path), torch.bfloat16)


def _upscaler(ctx: g.Context, upscaler: g.ModelFileRef, residency: str = "auto"):
    path = Path(ctx.resolve_model(upscaler))
    key = f"graft.ltx.upscaler:{upscaler.sha256 or path}"
    return ctx.models.get(key, arch=ARCH, label=upscaler.name or path.name, residency=residency, load=lambda: _load(path))


def _vae_stats(ctx: g.Context, vae: g.ModelHandle) -> tuple[torch.Tensor, torch.Tensor]:
    vae_entry = ctx.models.materialize(vae)
    with ctx.models.use(vae_entry):
        return vae_entry.module.latents_mean.clone(), vae_entry.module.latents_std.clone()


def upscale_latent(module, samples: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return _up.upscale(module, samples, mean, std)


# --- DFR (keyframe canvas) ------------------------------------------------------------------------------------------------

DFR_KEYFRAMES = f"Opaque<{_dfr.KIND}>"
DFR_MODES = ["slots", "pinned"]
KEYFRAME_METHODS = ["upscale", "rebuild"]


def _joint(latent: g.LatentValue, what: str) -> tuple[torch.Tensor, torch.Tensor]:
    parts = latent.parts or {}
    video, audio = parts.get("video"), parts.get("audio")
    if video is None or audio is None or video.ndim != 5 or audio.ndim != 3:
        raise g.UserError(f"{what} takes a joint LTX-2.5 audio-video latent (Empty LTX-2.5 latent, or the output of a DFR node)")
    return video, audio


def _clip_fps(latent: g.LatentValue, positive: g.ConditioningValue) -> float:
    if latent.fps:
        return float(latent.fps)
    extras = (positive.entries[0].extras or {}) if positive.entries else {}
    return float(extras.get("frame_rate") or 24.0)


def _dfr_conditions(ctx: g.Context, positive: g.ConditioningValue, h: int, w: int, scale: int) -> list[tuple[int, torch.Tensor, float, int]]:
    """Frame guides (LTX frame guides) of the prompt as DFR conditions: (pixel frame on the original request * scale, latent,
    strength, pixel frames)."""
    if not positive.entries:
        raise g.UserError("a DFR pass needs an encoded prompt")
    out = []
    for guide in (positive.entries[0].extras or {}).get(GUIDES) or []:
        lat = guide["latent"]
        if guide.get("kind", "frame") != "frame":
            ctx.log.warning("DFR passes take frame guides only; a %s guide is ignored (wire an IC-LoRA reference into reference)", guide.get("kind"))
            continue
        if tuple(lat.shape[3:]) != (h, w):
            raise g.UserError(f"a frame guide of {lat.shape[4] * 32}x{lat.shape[3] * 32} does not match this {w * 32}x{h * 32} pass: apply the "
                              "guides with LTX frame guides at this size")
        out.append((int(guide.get("frame", 0)) * scale, lat[:1].float(), float(guide.get("strength", 1.0)), int(guide.get("pixels", 1))))
    return out


@contextmanager
def _network(ctx: g.Context, model: g.ModelHandle):
    """The transformer on the compute device with the model's LoRAs and memory mode (as the Sampler places it), its compute dtype."""
    from graft_core.toolkit import attention
    from graft_core.toolkit.images import compute_device
    from graft_core.toolkit.lora import use_model
    from graft_core.toolkit.sampling import compute_dtype

    if model.descriptor.get("variant") == "dev":
        ctx.log.warning("DFR follows the distilled schedule at CFG 1; this is the dev model")
    with attention.using(model.descriptor.get("attention")), use_model(ctx, model) as entry:
        yield entry.module, compute_device(ctx), compute_dtype("flow", entry.module, model.descriptor)


def _context(net, device, dtype, model: g.ModelHandle, positive: g.ConditioningValue):
    from graft_ltx.dit.adapter import LtxAdapter

    return LtxAdapter(net, device, dtype=dtype, descriptor=model.descriptor).context(positive.entries[0])


def _av(video: torch.Tensor, audio: torch.Tensor, latent: g.LatentValue, fps: float) -> g.LatentValue:
    return with_samples(latent, video, noise_mask=None, parts={"video": video, "audio": audio}, part_masks=None, fps=float(fps))


def _read(ctx: g.Context, model: g.ModelHandle, positive: g.ConditioningValue, latent: g.LatentValue) -> None:
    """Names what a DFR node does not read of its inputs: it samples by itself, with one prompt and the model's attention choice."""
    unread_settings(ctx, model, positive, reads=["attention"])
    if len(positive.entries) > 1:
        ctx.log.warning("This node reads one prompt: of the %d that Combine conditioning joined it takes the first", len(positive.entries))
    if latent.noise_mask is not None or latent.part_masks:
        ctx.log.warning("This node does not read the latent's noise mask: the whole clip is sampled. Use the Sampler to repaint a part")


def _check_keyframes(state: _dfr.DfrKeyframes, h: int, w: int, what: str) -> None:
    if tuple(state.latents.shape[3:]) != (h, w):
        raise g.UserError(f"the DFR keyframes are {state.latents.shape[4] * 32}x{state.latents.shape[3] * 32} and {what} is {w * 32}x{h * 32}: "
                          "bring them to the same size with LTX DFR upscale")


@g.node(
    id="LTXDFRSample",
    version="1.0",
    title="LTX DFR pass",
    category="video/ltx",
    keywords=["DFR", "diffusion fidelity rendering", "keyframe slots", "keyframe canvas", "ltx 1080p", "spatial epilogue", "LTX2DFRPipeline"],
    description="One DFR pass of LTX-2.5 distilled (the keyframe canvas): the clip is padded to whole segments of 3 or 4 latent "
                "frames and the model generates one extra single-frame keyframe at every segment border along with the video "
                "(mode slots), or re-denoises a canvas with the keyframes of the previous pass pinned at keyframe_strength (mode "
                "pinned, the spatial epilogue). Without keyframes it starts the canvas (stage 1, usually at half size); with the "
                "keyframes of a pass it continues it (stage 2 after LTX DFR upscale, seeded from the latent). frame_tiles > 0 tiles "
                "the network call (height and width in two, time in frame_tiles cut on the keyframe seams) and blends the "
                "predictions every step. freeze_audio keeps the audio as it is while the video still listens to it. Frame "
                "guides in the prompt (LTX frame guides at this size) are honoured; reference is an IC-LoRA reference video "
                "(the stage-1 latent at a fraction of this size). The output keeps the padded canvas: LTX DFR trim before decoding.",
    inputs=[
        In("model", "Model<ltx2>"),
        In("positive", "Conditioning<ltx2>"),
        In("latent", "Latent<ltx2>", description="Joint latent: Empty LTX-2.5 latent (stage 1) or the latent of a previous DFR node."),
        In("keyframes", DFR_KEYFRAMES, optional=True, label="DFR keyframes", description="The keyframes of a previous DFR node."),
        In("reference", "Latent<ltx2>", optional=True, description="IC-LoRA reference (e.g. the stage-1 latent); its size sets the scale."),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        In("sigmas", "String", default=", ".join(f"{s:g}" for s in _dfr.DISTILLED),
           description="The pass's schedule without the final 0 (stage 1: the 8 distilled sigmas; stage 2 and the epilogue: "
                       "0.909375, 0.725, 0.421875). The first sigma is the noise the canvas starts at."),
        In("mode", "String", default="slots", choices=DFR_MODES,
           description="slots: generate the keyframes with the video; pinned: hold the given keyframes (epilogue)."),
        In("keyframe_strength", "Float", default=_dfr.EPILOGUE_STRENGTH, min=0.0, max=1.0, step=0.01, advanced=True,
           description="Strength of pinned keyframes (1 holds them clean)."),
        In("freeze_audio", "Bool", default=False, widget=g.w.toggle(),
           description="Keep the latent's audio unchanged (the epilogue follows the stage-1 sound)."),
        In("frame_tiles", "Int", default=0, min=0, max=16,
           description="0: one network call per step; n: 2 x 2 spatial tiles and n tiles in time, blended each step."),
    ],
    outputs=[Out("latent", "Latent<ltx2>"), Out("keyframes", DFR_KEYFRAMES, label="DFR keyframes")],
    device="gpu",
    models=["model"],
    chain=True,
)
def ltx_dfr_sample(ctx: g.Context, *, model: g.ModelHandle, positive: g.ConditioningValue, latent: g.LatentValue, seed: int, sigmas: str,
                   mode: str, freeze_audio: bool, frame_tiles: int, keyframes: _dfr.DfrKeyframes | None = None,
                   reference: g.LatentValue | None = None, keyframe_strength: float = _dfr.EPILOGUE_STRENGTH) -> dict:
    _read(ctx, model, positive, latent)
    if mode not in DFR_MODES:
        raise g.UserError(f"mode must be one of {DFR_MODES}, got {mode!r}")
    video, audio = _joint(latent, "LTX DFR pass")
    b, c, f, h, w = video.shape
    fps = _clip_fps(latent, positive)
    sig = _dfr.parse_sigmas(sigmas)
    state = keyframes
    if state is None:
        if mode == "pinned":
            raise g.UserError("mode pinned holds the keyframes of a previous DFR pass: wire them into keyframes")
        requested = (f - 1) * _dfr.TEMPORAL + 1
        try:
            canvas, segment, positions = _dfr.layout().resolve_canvas(requested, _dfr.TEMPORAL)
        except ValueError as err:
            raise g.UserError(f"DFR: {err}") from err
        lf = (canvas - 1) // _dfr.TEMPORAL + 1
        if lf > f:
            video = torch.cat([video, video.new_zeros((b, c, lf - f, h, w))], dim=2)
        n_audio = round(canvas / fps * _dfr.AUDIO_RATE)
        if audio.shape[2] < n_audio:
            audio = torch.cat([audio, audio.new_zeros((b, audio.shape[1], n_audio - audio.shape[2]))], dim=2)
        seconds, rounds = canvas / fps, 0
        ctx.log.info("DFR canvas: %d frames padded to %d (segments of %d frames), keyframes at %s", requested, canvas, segment, positions)
    else:
        _check_keyframes(state, h, w, "this latent")
        canvas = (f - 1) * _dfr.TEMPORAL + 1
        positions, requested, seconds, rounds = list(state.positions), state.frames, state.seconds, state.rounds
        if positions and max(positions) > canvas - 1:
            raise g.UserError(f"the DFR keyframes reach frame {max(positions)} but this latent has {canvas} frames: wire the latent of the "
                              "same DFR chain")
    conditions = _dfr_conditions(ctx, positive, h, w, 2**rounds)
    ref, ref_scale = None, 1
    if reference is not None:
        ref = (reference.parts or {}).get("video", reference.samples)
        if ref.ndim != 5 or h % ref.shape[3] or w % ref.shape[4] or h // ref.shape[3] != w // ref.shape[4]:
            raise g.UserError(f"the reference latent {tuple(ref.shape)} must be this {w * 32}x{h * 32} pass at a whole fraction of its size")
        ref_scale = h // ref.shape[3]
    slots = positions if mode == "slots" else []
    slot_init = state.latents if state is not None and mode == "slots" else None
    pinned = ([(p, state.latents[:, :, i : i + 1], float(keyframe_strength)) for i, p in enumerate(positions)] if mode == "pinned" else [])
    cfps = _dfr.conditioning_fps(fps)
    gen = torch.Generator().manual_seed(int(seed))
    with _network(ctx, model) as (net, device, dtype), torch.inference_mode():
        if slots and not getattr(net.config, "use_keyframes_abs_pos_embedding", False):
            raise g.Unsupported("DFR generates keyframe slots, which needs the learned keyframe embedding of LTX-2.5 (this transformer has none)")
        context = _context(net, device, dtype, model, positive)
        cv = _dfr.prepare(net, video, fps=cfps, noise_scale=sig[0], generator=gen, device=device, conditions=conditions, keyframes=pinned,
                          slots=slots, slot_init=slot_init, reference=ref, reference_scale=ref_scale)
        a = audio.to(device, torch.float32).transpose(1, 2)
        level = 0.0 if freeze_audio else sig[0]
        a = level * torch.randn(a.shape, generator=gen, dtype=torch.float32).to(device) + (1 - level) * a
        plan = _dfr.epilogue_plan(cv, int(frame_tiles), tuple(positions)) if frame_tiles > 0 else None
        x, a = _dfr.denoise(net, cv, context=context, sigmas=sig, fps=cfps, audio=a, dtype=dtype, freeze_audio=bool(freeze_audio), plan=plan,
                            step=ctx.step_callback(len(sig), arch=ARCH))
        out_video, slot_latents = _dfr.split(cv, x, len(slots))
    ctx.log.info("LTX DFR pass: %dx%d, %d frames (request %d) at %g fps, %s, %d steps sigma %.4g -> 0, %s, audio %s%s", w * 32, h * 32, canvas,
                 requested, fps, f"{len(slots)} keyframe slots" if slots else f"{len(pinned)} keyframes pinned at {keyframe_strength:g}",
                 len(sig), sig[0], f"{len(plan)} tiles" if plan else "untiled", "frozen" if freeze_audio else "denoised",
                 f", IC reference 1/{ref_scale}" if ref is not None else "")
    out_state = (_dfr.DfrKeyframes(slot_latents.float().cpu(), tuple(positions), requested, seconds, rounds) if slots else state)
    return {"latent": _av(out_video.float().cpu(), a.transpose(1, 2).float().cpu().contiguous(), latent, fps), "keyframes": out_state}


@g.node(
    id="LTXDFRTemporalRefine",
    version="1.0",
    title="LTX DFR temporal refine",
    category="video/ltx",
    keywords=["DFR", "temporal refine", "frame interpolation", "double frame rate", "LTX2DFRTemporalRefinePipeline", "temporal upscale"],
    description="One temporal round of DFR: the temporal latent upscaler doubles the canvas in time (and the frame rate), then the "
                "canvas is denoised in tiles cut on the keyframe seams (2, 4, ... tiles in rounds 1, 2, ...): each tile holds its "
                "seam keyframes at 0.95, generates a new keyframe in the middle of every segment and listens to its window of the "
                "stage-1 audio, which stays as it is; ancestral Euler with eta 0.5 on 0.975, 0.909375, 0.725, 0.421875. The tiles "
                "are stitched on the seams and the keyframes merged. Run it once per doubling.",
    inputs=[
        In("model", "Model<ltx2>"),
        In("positive", "Conditioning<ltx2>"),
        In("latent", "Latent<ltx2>", description="The latent of the previous DFR node."),
        In("keyframes", DFR_KEYFRAMES, label="DFR keyframes"),
        In("upscaler", "ModelFile<latent_upscaler>", label="Temporal upscaler", widget=g.w.model("latent_upscaler")),
        In("vae", "Vae<ltx2>", label="VAE", description="The LTX-2.5 video VAE (its latent statistics)."),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        In("sigmas", "String", default=", ".join(f"{s:g}" for s in _dfr.ROUND), advanced=True),
        In("eta", "Float", default=_dfr.ETA, min=0.01, max=1.0, step=0.01, advanced=True, description="Ancestral noise of each step."),
        g.residency_input(),
    ],
    outputs=[Out("latent", "Latent<ltx2>"), Out("keyframes", DFR_KEYFRAMES, label="DFR keyframes")],
    device="gpu",
    models=["model", "vae", "upscaler"],
    chain=True,
)
def ltx_dfr_temporal(ctx: g.Context, *, model: g.ModelHandle, positive: g.ConditioningValue, latent: g.LatentValue,
                     keyframes: _dfr.DfrKeyframes, upscaler: g.ModelFileRef, vae: g.ModelHandle, seed: int, sigmas: str, eta: float = _dfr.ETA,
                     residency: str = "auto") -> dict:
    from graft_core.toolkit.images import compute_device

    _read(ctx, model, positive, latent)
    video, audio = _joint(latent, "LTX DFR temporal refine")
    _, _, f, h, w = video.shape
    _check_keyframes(keyframes, h, w, "this latent")
    if eta <= 0:
        raise g.UserError("a temporal round needs a stochastic step (eta > 0)")
    fps = _clip_fps(latent, positive)
    sig = _dfr.parse_sigmas(sigmas)
    canvas = (f - 1) * _dfr.TEMPORAL + 1
    entry = _upscaler(ctx, upscaler, residency)
    mean, std = _vae_stats(ctx, vae)
    with ctx.models.use(entry, device=compute_device(ctx)):
        if not getattr(entry.module, "temporal", False):
            raise g.UserError(f"{upscaler.name or 'the upscaler'} is a spatial upscaler: a temporal round needs the temporal x2 file")
        up = upscale_latent(entry.module, video, mean, std)
    conditions = _dfr_conditions(ctx, positive, h, w, 1)
    rnd = keyframes.rounds + 1
    n_tiles = len(_dfr.layout().temporal_tile_plan([2 * p for p in keyframes.positions], 2 * (canvas - 1) + 1, 2**rnd, _dfr.TEMPORAL))
    with _network(ctx, model) as (net, device, dtype), torch.inference_mode():
        if not getattr(net.config, "use_keyframes_abs_pos_embedding", False):
            raise g.Unsupported("DFR rounds generate keyframe slots, which needs the learned keyframe embedding of LTX-2.5")
        context = _context(net, device, dtype, model, positive)
        out_video, state = _dfr.temporal_round(net, up.to(device), keyframes, context=context,
                                               audio=audio.to(device, torch.float32).transpose(1, 2), fps=fps, seed=int(seed), dtype=dtype,
                                               conditions=conditions, sigmas=sig, eta=float(eta),
                                               step=ctx.step_callback(len(sig) * n_tiles, arch=ARCH))
    ctx.log.info("LTX DFR temporal round %d: %d -> %d frames, %g -> %g fps, %d tiles x %d steps, %d keyframes", rnd, canvas,
                 2 * (canvas - 1) + 1, fps, 2 * fps, n_tiles, len(sig), len(state.positions))
    state = replace(state, latents=state.latents.float().cpu())
    return {"latent": _av(out_video.float().cpu(), audio, latent, 2 * fps), "keyframes": state}


def _lanczos2(pixels: torch.Tensor) -> torch.Tensor:
    """[B, 3, H, W] in 0..1 -> [B, 3, 2H, 2W] through 8-bit PIL Lanczos (the reference's resize)."""
    import numpy as np
    from PIL import Image

    out = []
    for frame in pixels:
        rgb = (frame.float().clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        img = Image.fromarray(rgb, mode="RGB")
        img = img.resize((img.width * 2, img.height * 2), resample=Image.Resampling.LANCZOS)
        out.append(torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1))
    return torch.stack(out)


@g.node(
    id="LTXDFRUpscale",
    version="1.0",
    title="LTX DFR upscale",
    category="video/ltx",
    keywords=["DFR", "spatial upscale", "latent upsampler", "epilogue", "keyframes", "x2"],
    description="Double a DFR canvas in space with the spatial latent upscaler, keyframes included: upscale passes every keyframe "
                "through the upscaler on its own (before stage 2); rebuild decodes each keyframe to a picture, enlarges it 2x "
                "(Lanczos) and encodes it again (before the spatial epilogue, whose keyframes are finished frames pinned clean). "
                "The audio is kept.",
    inputs=[
        In("latent", "Latent<ltx2>"),
        In("keyframes", DFR_KEYFRAMES, label="DFR keyframes"),
        In("upscaler", "ModelFile<latent_upscaler>", label="Spatial upscaler", widget=g.w.model("latent_upscaler")),
        In("vae", "Vae<ltx2>", label="VAE", requires=["encoder"]),
        In("keyframes_method", "String", default="upscale", choices=KEYFRAME_METHODS),
        g.residency_input(),
    ],
    outputs=[Out("latent", "Latent<ltx2>"), Out("keyframes", DFR_KEYFRAMES, label="DFR keyframes")],
    device="gpu",
    models=["vae", "upscaler"],
)
def ltx_dfr_upscale(ctx: g.Context, *, latent: g.LatentValue, keyframes: _dfr.DfrKeyframes, upscaler: g.ModelFileRef, vae: g.ModelHandle,
                    keyframes_method: str = "upscale", residency: str = "auto") -> dict:
    from graft_core.toolkit.family import vae_for
    from graft_core.toolkit.images import compute_device

    if keyframes_method not in KEYFRAME_METHODS:
        raise g.UserError(f"keyframes_method must be one of {KEYFRAME_METHODS}, got {keyframes_method!r}")
    video, audio = _joint(latent, "LTX DFR upscale")
    _check_keyframes(keyframes, *video.shape[3:], "the latent")
    entry = _upscaler(ctx, upscaler, residency)
    mean, std = _vae_stats(ctx, vae)
    kf = keyframes.latents
    with ctx.models.use(entry, device=compute_device(ctx)):
        if getattr(entry.module, "temporal", False):
            raise g.UserError(f"{upscaler.name or 'the upscaler'} is the temporal upscaler: LTX DFR upscale needs the spatial x2 file")
        out = upscale_latent(entry.module, video, mean, std).cpu()
        if keyframes_method == "upscale":
            planes = [upscale_latent(entry.module, kf[:, :, i : i + 1], mean, std).cpu() for i in range(kf.shape[2])]
    if keyframes_method == "rebuild":
        codec = vae_for(vae.descriptor)
        vae_entry = ctx.models.materialize(vae)
        planes = []
        with ctx.models.use(vae_entry), torch.inference_mode():
            for i in range(kf.shape[2]):  # one still at a time: the causal VAE would let stacked planes bleed into each other
                pixels = codec.decode(vae_entry.module, kf[:, :, i : i + 1], check=ctx.check_cancelled)[:, :, 0]
                big = _lanczos2(pixels).unsqueeze(2)
                planes.append(codec.encode(vae_entry.module, big, check=ctx.check_cancelled).float().cpu())
    state = replace(keyframes, latents=torch.cat(planes, dim=2))
    ctx.log.info("LTX DFR upscale: %s -> %s, %d keyframes by %s", tuple(video.shape), tuple(out.shape), kf.shape[2], keyframes_method)
    return {"latent": _av(out, audio, latent, latent.fps or 24.0), "keyframes": state}


@g.node(
    id="LTXDFRTrim",
    version="1.0",
    title="LTX DFR trim",
    category="video/ltx",
    keywords=["DFR", "trim canvas", "padding", "ltx"],
    description="Cut a DFR canvas back to the requested length (the canvas is padded to whole keyframe segments, and doubles with "
                "every temporal round): the video to the frames asked for, the audio to the same duration. Then Split audio-video "
                "latent and decode.",
    inputs=[In("latent", "Latent<ltx2>"), In("keyframes", DFR_KEYFRAMES, label="DFR keyframes")],
    outputs=[Out("latent", "Latent<ltx2>")],
    device="cpu",
)
def ltx_dfr_trim(ctx: g.Context, *, latent: g.LatentValue, keyframes: _dfr.DfrKeyframes) -> dict:
    video, audio = _joint(latent, "LTX DFR trim")
    keep = min(video.shape[2], _dfr.trim(keyframes.frames))
    fps = float(latent.fps or 24.0)
    n_audio = min(audio.shape[2], round(keyframes.frames / fps * _dfr.AUDIO_RATE) + 1)
    ctx.log.info("LTX DFR trim: %d -> %d latent frames (%d frames at %g fps), audio %d -> %d latents", video.shape[2], keep,
                 keyframes.frames, fps, audio.shape[2], n_audio)
    return {"latent": _av(video[:, :, :keep].contiguous(), audio[:, :, :n_audio].contiguous(), latent, fps)}
