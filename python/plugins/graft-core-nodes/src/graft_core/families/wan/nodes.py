"""Wan nodes: LoadWanModel (the DiT), LoadWanTextEncoder (umT5-XXL), TextEncodeWan and WanImageToVideo (start picture,
end picture and CLIP vision features for image to video and first/last frame to video). Sampling, latents, LoRA and the
video VAE nodes are the shared ones: Load VAE (family wan21 for the Wan 2.1 VAE, wan22 for the Wan 2.2 VAE),
Empty latent (frames) for text to video, Sampler (model_2 = the low-noise expert of Wan 2.2 A14B), VAE decode video."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.components.vae.registry import vae_for
from graft_core.families.wan import config as C
from graft_core.families.wan import loaders  # noqa: F401  (registers the model loader)
from graft_core.families.wan.adapter import CLIP_KEY, CONCAT_KEY
from graft_core.families.wan.inspect import NotWan, inspect
from graft_core.families.wan.text import encode
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.family.latent import shape_for
from graft_core.family.registry import find_family
from graft_core.loading.state_dict import WeightsFormatError, read_header
from graft_core.sampling.settings import with_inputs
from graft_core.text.schedule import schedulable
from graft_core.video.guides import FRAME_GUIDES

ARCHS = ("wan21", "wan22")
FPS = C.FPS
MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
TE_STORAGE = ["auto", "bf16", "fp8_e4m3fn"]
TE_DEVICES = ["auto", "gpu", "stream", "cpu"]
# The plain networks; every other Wan network (VACE, Fun, Animate, ...) has a loader of its own.
PLAIN = ("wan21.t2v1_3b", "wan21.t2v14b", "wan21.i2v14b", "wan21.flf2v14b", "wan21.magref14b", "wan21.fun14b", "wan21.a14b_t2v", "wan21.a14b_i2v",
         "wan22.ti2v5b")
CLIP_LOADER = "graft_core.wan_clip_vision"
CLIP_SIZE = 224  # the reference resizes the pictures to 224 x 224 (bicubic) for CLIP ViT-H/14 (the tower's image size)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
GUIDES_TY = f"Opaque<{FRAME_GUIDES}>"
_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8_e4m3fn": 1, "fp8_e5m2": 1, "int8": 1}


def sampling_block(variant: str) -> dict:
    """The descriptor's sampling block of a variant: flow, the release's sigma shift, the A14B experts."""
    v = C.VARIANTS[variant]
    block: dict[str, Any] = {"kind": "flow", "prediction": "flow", "shift": {"mode": "shift", "shift": v.shift}}
    if v.experts:
        block["experts"] = [dict(e) for e in v.experts]
    return block


def _nbytes(path, info, weight_dtype: str) -> int:
    size = path.stat().st_size
    if weight_dtype == "auto" or info.gguf or info.quant:
        return size
    return int(size * _BYTES[weight_dtype] / _BYTES.get(info.storage, 2))


@g.node(
    id="LoadWanModel",
    was=["LoadWan"],
    version="1.2",
    title="Load Wan model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "wan", "wan 2.1", "wan 2.2", "wan2.1", "wan2.2", "t2v", "i2v", "flf2v", "ti2v", "a14b", "high noise",
        "low noise", "video model", "diffusion model loader", "load unet", "load diffusion model", "unet",
    ],
    description="Load a Wan 2.1 or Wan 2.2 video DiT from a single file (bf16, fp16, scaled fp8, the other quantised formats and "
                "GGUF stay as stored): T2V 1.3B / 14B, I2V 14B, FLF2V 14B, the Wan 2.2 A14B high- and low-noise experts (T2V and "
                "I2V) and TI2V 5B. The variant and its schedule (sigma shift, steps, guidance) come from the file's shapes; expert "
                "tells Wan 2.1 14B from a Wan 2.2 A14B expert when the file name does not. Wire the high-noise expert to the "
                "Sampler's model and the low-noise one to model_2. A 14B model larger than the card streams block by block; "
                "a VRAM budget keeps that much of it on the card and streams the rest.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", PLAIN)),
        In("expert", "String", default="auto", choices=C.CHOICES,
           description="auto: read from the file name (high_noise / low_noise); wan2.1 for a Wan 2.1 14B file."),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the plain linear weights (auto: as the file; quantised files stay as stored). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        In("budget_gb", "Float", default=0.0, min=0.0, max=256.0, step=0.5, advanced=True, label="VRAM budget (GB)",
           description="0: no cap. Otherwise the GB of this model kept on the card; the rest streams block by block (partial residency)."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_wan(ctx: g.Context, *, file: g.ModelFileRef, expert: str, weight_dtype: str, memory_mode: str, budget_gb: float = 0.0,
             residency: str = "auto") -> dict:
    if expert not in C.CHOICES or weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"expert must be one of {C.CHOICES}, weight_dtype one of {WEIGHT_DTYPES}, memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = inspect(path)
    except (NotWan, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    cfg = info.config
    variant, role = C.variant_of(cfg.model_type, cfg.dim, name, expert)
    arch = variant.split(".")[0]
    nbytes = _nbytes(path, info, weight_dtype)
    extra = {"budget_gb": float(budget_gb)} if budget_gb and budget_gb > 0 else {}
    desc = component(loaders.LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=arch,
                     nbytes=nbytes, variant=variant, sampling=sampling_block(variant), compute_dtype="bf16", weight_dtype=weight_dtype,
                     storage=info.storage, memory_mode=memory_mode,
                     options={"expert": role, "dim": cfg.dim, "ffn_dim": cfg.ffn_dim, "model_type": cfg.model_type, **extra})
    desc = g.with_residency(desc, residency)
    v = C.VARIANTS[variant]
    ctx.log.info("transformer %s: %s%s (%s), %d blocks, width %d, %d input channels, file storage %s%s, about %.2f GB; defaults: "
                 "shift %g, %d steps, CFG %g, %g fps%s", name, v.title, f" {role}-noise expert" if role else "",
                 "set by the node" if expert != "auto" else "from the shapes and the file name", cfg.num_layers, cfg.dim, cfg.in_dim,
                 info.storage, f" ({info.quant})" if info.quant else "", nbytes / 1e9, v.shift, v.steps, v.cfg, v.fps,
                 f"; VRAM budget {budget_gb:g} GB (the rest streams)" if extra else "")
    if role == "low":
        ctx.log.info("this is the low-noise expert: wire it to the Sampler's model_2 and the high-noise expert to model")
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=arch,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="LoadWanTextEncoder",
    version="1.1",
    title="Load Wan text encoder",
    category="loaders/text-encoders",
    keywords=["CLIPLoader", "umt5", "umt5-xxl", "umt5_xxl", "t5", "wan text encoder"],
    description="Load the umT5-XXL text encoder of Wan 2.1 / 2.2 (bf16, fp16, scaled fp8 or GGUF; the file's embedded "
                "tokenizer or the bundled one). family auto follows the model it is wired with: wan21 for Wan 2.1 and Wan 2.2 A14B, wan22 for Wan 2.2 TI2V 5B.",
    type_params={"A": g.arch(from_input_or_model_file=("family", "file"))},
    inputs=[
        In("file", "ModelFile<text_encoder>", widget=g.w.model("text_encoder", "umt5_xxl", arch_from=("family", dict.fromkeys(ARCHS, "umt5_xxl")))),
        In("family", "String", default="auto", choices=["auto", *ARCHS], const_only=True,
           description="auto: the family of the model it is wired with. wan21: Wan 2.1 and Wan 2.2 A14B (16-channel latent); wan22: Wan 2.2 TI2V 5B (48-channel latent)."),
        In("weight_dtype", "String", default="auto", choices=TE_STORAGE, advanced=True,
           description="Storage of the linear weights (auto: as the file). Compute is bf16.", was=["storage"]),
        In("device", "String", default="auto", choices=TE_DEVICES, advanced=True,
           description="auto follows the worker's memory mode; stream runs it block by block from RAM; cpu never uses the card."),
        g.residency_input(),
    ],
    outputs=[Out("clip", "Clip<A>", label="Text encoder")],
    device="cpu",
    cache="memory",
)
def load_wan_text_encoder(ctx: g.Context, *, file: g.ModelFileRef, family: str, weight_dtype: str, device: str, residency: str = "auto") -> dict:
    from graft_core.text.loader import load_text_encoder

    if family == "auto":
        raise g.UserError(f"{file.name or 'this file'} serves Wan 2.1 / 2.2 A14B and Wan 2.2 TI2V 5B, and no model is wired to tell which: set family to wan21 or wan22")
    if family not in ARCHS:
        raise g.UserError(f"family must be auto or one of {list(ARCHS)}, got {family!r}")
    return {"clip": load_text_encoder(ctx, file, arch=family, slot="t5", weight_dtype=weight_dtype, device=device, residency=residency, expect=("umt5",))}


@g.node(
    id="TextEncodeWan",
    version="1.0",
    title="Text encode (Wan)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "prompt", "positive prompt", "negative prompt", "wan", "umt5"],
    description="Encode a prompt for Wan with umT5-XXL (the release recipe: HTML entities decoded, whitespace collapsed, at most "
                "512 tokens, padding zeroed). Plain text: weight markup is removed. The Wan templates use the release's "
                "negative prompt.",
    type_params={"A": g.arch()},
    inputs=[
        In("clip", "Clip<A>", label="Text encoder"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
    ],
    outputs=[Out("conditioning", "Conditioning<A>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
@schedulable("text")
def text_encode_wan(ctx: g.Context, *, clip: g.ModelHandle, text: str) -> dict:
    if clip.arch not in ARCHS:
        raise g.UserError(f"Text encode (Wan) takes a Wan text encoder (family wan21 or wan22), got {clip.arch}")
    context = encode(ctx, clip, text)
    ctx.log.info("encoded %d tokens", context.shape[1])
    return {"conditioning": g.ConditioningValue(arch=clip.arch, entries=[g.CondEntry(cross_attn=context)])}


# -- image to video ----------------------------------------------------------------------------------------------------

def fit(image: g.ImageValue, width: int, height: int) -> torch.Tensor:
    """The first picture of `image`, scaled to cover width x height and centre-cropped: `[H, W, 3]` in 0..1."""
    x = image.tensor[:1, ..., :3].float().permute(0, 3, 1, 2)
    h, w = x.shape[-2:]
    scale = max(width / w, height / h)
    nh, nw = max(height, round(h * scale)), max(width, round(w * scale))
    if (nh, nw) != (h, w):
        x = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True)
    top, left = (nh - height) // 2, (nw - width) // 2
    return x[0, :, top:top + height, left:left + width].clamp(0, 1).permute(1, 2, 0).contiguous()


def frame_mask(frames: int, latents: int, h: int, w: int, keep: list[int]) -> torch.Tensor:
    """The I2V mask `[1, 4, T, h, w]` (Wan2.1 `image2video.py`): 1 at the kept pixel frames, frame 0 repeated 4 times so
    the pixel frames fold into latent frames of 4 channels."""
    m = torch.zeros(1, frames, h, w)
    for f in keep:
        m[:, f] = 1.0
    m = torch.cat([m[:, :1].repeat(1, 4, 1, 1), m[:, 1:]], dim=1)
    return m.view(1, latents, 4, h, w).transpose(1, 2).contiguous()


@g.model_loader(CLIP_LOADER)
def load_clip_vision(descriptor: dict[str, Any]) -> Any:
    from graft_core.text.vision.towers import load_image_encoder

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[descriptor.get("dtype", "fp32")]
    return load_image_encoder(descriptor["path"], device="cpu", dtype=dtype).model


def clip_features(model: Any, pictures: torch.Tensor) -> torch.Tensor:
    """CLIP ViT-H penultimate-layer tokens `[1, n * 257, 1280]` of `pictures` `[n, H, W, 3]` in 0..1 (the reference's
    `visual(..., use_31_block=True)`: 224 x 224 bicubic, CLIP normalisation, the output of every block but the last)."""
    p = next(model.parameters())
    x = pictures.permute(0, 3, 1, 2).to(g.module_device(model), torch.float32)
    side = int(getattr(getattr(model, "config", None), "image_size", CLIP_SIZE) or CLIP_SIZE)
    x = F.interpolate(x, size=(side, side), mode="bicubic", align_corners=False)
    mean = torch.tensor(CLIP_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device).view(1, 3, 1, 1)
    out = model(pixel_values=((x - mean) / std).to(p.dtype), output_hidden_states=True)
    tokens = out.hidden_states[-2].float()
    return tokens.reshape(1, -1, tokens.shape[-1]).cpu()


def _clip_descriptor(ctx: g.Context, ref: g.ModelFileRef, device: torch.device) -> dict:
    from graft_core.text.vision.towers import detect_image_encoder

    path = ctx.resolve_model(ref)
    header, _ = read_header(path)
    try:
        info = detect_image_encoder(header)
    except ValueError as err:
        raise g.UserError(f"{ref.name or path.name}: {err}") from err
    if info.kind != "clip":
        raise g.UserError(f"{ref.name or path.name} is a {info.kind} encoder; Wan takes CLIP ViT-H/14 (clip_vision_h)")
    dtype = "fp16" if device.type == "cuda" else "fp32"
    params = sum(int(torch.Size(getattr(t, "shape", ())).numel()) for t in header.values())
    return component(CLIP_LOADER, "clip vision", ref=ref, path=path, identity=file_identity(ref, path), dtype=dtype, arch="clip_vision",
                     nbytes=params * (2 if dtype == "fp16" else 4))


@g.node(
    id="WanImageToVideo",
    version="1.2",
    title="Wan image to video",
    category="conditioning/video",
    keywords=["WanImageToVideo", "WanFirstLastFrameToVideo", "image to video", "i2v", "flf2v", "first last frame", "start frame",
              "end frame", "keyframes", "frame guides", "ti2v", "wan"],
    description="Image-to-video conditioning for Wan. With the Wan 2.1 VAE (I2V 14B, FLF2V 14B, Wan 2.2 I2V A14B): the start "
                "picture (and the end picture for first/last frame) is encoded with gray frames between into the conditioning "
                "channels, with its frame mask, on both prompts; the CLIP vision file (clip_vision_h) adds the pictures' CLIP "
                "features, which Wan 2.1 I2V and FLF2V need (Wan 2.2 A14B does not read them). Keyframe guides (Frame guide "
                "nodes) place pictures at any frame the same way: frame 0 is the start picture, -1 the end picture. With the "
                "Wan 2.2 VAE (TI2V 5B): the start picture becomes latent frame 0, kept clean while the rest is generated. "
                "Without pictures the latent is empty (text to video). The latent is the clip to sample; frames counts its pictures (4n+1).",
    type_params={"A": g.arch()},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>"),
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("start_image", "Image", optional=True),
        In("end_image", "Image", optional=True, description="First/last frame to video (Wan 2.1 FLF2V, Wan 2.2 I2V A14B)."),
        In("guides", GUIDES_TY, optional=True, label="Frame guides",
           description="Keyframes from Frame guide nodes (role keyframe): each picture, or run of frames, is kept at its frame. "
                       "Frame 0 stands for the start picture and the last frame for the end picture; a guide and a picture on "
                       "the same frame is refused."),
        In("clip_vision", "ModelFile<clip_vision>", label="CLIP vision", optional=True, widget=g.w.model("clip_vision"),
           description="CLIP ViT-H/14 (clip_vision_h): needed by Wan 2.1 I2V and FLF2V."),
        In("width", "Int", default=832, min=32, max=4096, step=16),
        In("height", "Int", default=480, min=32, max=4096, step=16),
        In("frames", "Int", default=81, min=1, max=1025, step=4, description="Pixel frames (4n+1).", was=["length"]),
        In("batch", "Int", default=1, min=1, max=16, advanced=True),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>"), Out("latent", "Latent<A>")],
    device="gpu",
    models=["vae", "clip_vision"],
)
def wan_image_to_video(ctx: g.Context, *, positive: g.ConditioningValue, negative: g.ConditioningValue, vae: g.ModelHandle,
                       width: int, height: int, frames: int, batch: int, start_image: g.ImageValue | None = None,
                       end_image: g.ImageValue | None = None, guides: Any = None, clip_vision: g.ModelFileRef | None = None) -> dict:
    arch = vae.arch
    if arch not in ARCHS:
        raise g.UserError(f"Wan image to video takes a Wan VAE (Load VAE with family wan21 or wan22), got {arch}")
    layout = find_family(arch).layout(arch)
    mult = layout.pixel_multiple
    if width % mult or height % mult:
        raise g.UserError(f"Wan ({arch}) needs sides that are multiples of {mult}, got {width}x{height}")
    shape = tuple(shape_for(layout, batch=batch, width=width, height=height, frames=frames))
    latents, lh, lw = (int(n) for n in shape[2:])
    asked, frames = frames, (latents - 1) * 4 + 1
    if frames != asked:
        ctx.log.info("%d frames rounded down to %d (4n+1)", asked, frames)
    fps = FPS[arch]
    if end_image is not None and start_image is None:
        raise g.UserError("an end picture needs a start picture as well")
    keys = keyframes(ctx, frames, width, height, layout, start_image, end_image, guides)
    if not keys:
        ctx.log.info("no pictures: an empty %d-frame latent (text to video)", frames)
        return {"positive": positive, "negative": negative, "latent": g.LatentValue(samples=torch.zeros(shape), arch=arch, fps=fps)}
    codec = vae_for(vae.descriptor)
    entry = ctx.models.materialize(vae)
    if arch == "wan22":  # TI2V: the start picture is latent frame 0, kept clean (noise mask 0, model time 0 on its tokens)
        if set(keys) != {0}:
            raise g.UserError("Wan 2.2 TI2V 5B takes a start picture only (frame 0); first/last frame and keyframes need a Wan 2.1 VAE "
                              "model (FLF2V, A14B I2V)")
        first = keys[0]
        with ctx.models.use(entry):
            z = codec.encode(entry.module, first.permute(2, 0, 1)[None, :, None].contiguous(), check=ctx.check_cancelled).float().cpu()
        samples = torch.zeros(shape)
        samples[:, :, :1] = z[:, :, :1]
        mask = torch.ones(1, 1, latents, lh, lw)
        mask[:, :, 0] = 0.0
        ctx.log.info("TI2V start picture %dx%d as latent frame 0 of %d", width, height, latents)
        return {"positive": positive, "negative": negative, "latent": g.LatentValue(samples=samples, arch=arch, noise_mask=mask, fps=fps)}
    if 0 not in keys:
        raise g.UserError("Wan image to video needs a picture at frame 0 (the start picture, or a keyframe guide at frame 0)")
    if len(keys) > 1 and frames < 5:
        raise g.UserError("first/last frame and keyframes need at least 5 frames")
    clip = torch.full((frames, height, width, 3), 0.5)  # 0 in the VAE's -1..1 range: the reference's zero frames
    for f, picture in keys.items():
        clip[f] = picture
    with ctx.models.use(entry):
        y = codec.encode(entry.module, clip.permute(3, 0, 1, 2).unsqueeze(0).contiguous(), check=ctx.check_cancelled).float().cpu()
    del clip
    concat = torch.cat([frame_mask(frames, latents, lh, lw, sorted(keys)), y[:, :, :latents]], dim=1)  # [1, 20, T, h, w]
    extras: dict[str, Any] = {CONCAT_KEY: concat}
    last = keys.get(frames - 1) if frames > 1 else None
    if clip_vision is not None:  # the start picture's CLIP tokens, and the end picture's for FLF2V
        device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
        cv = ctx.models.materialize(handle(_clip_descriptor(ctx, clip_vision, device)))
        with ctx.models.use(cv, device=device), torch.inference_mode():
            extras[CLIP_KEY] = clip_features(cv.module, keys[0][None] if last is None else torch.stack([keys[0], last]))
    inner = [f for f in sorted(keys) if f not in (0, frames - 1)]
    ctx.log.info("Wan image to video: %s%s, %d frames %dx%d (%d latent frames)%s", "start and end pictures" if last is not None else
                 "start picture", f", keyframes at {inner}" if inner else "", frames, width, height, latents,
                 f", CLIP features {tuple(extras[CLIP_KEY].shape)}" if CLIP_KEY in extras else ", no CLIP features")

    def add(cond: g.ConditioningValue) -> g.ConditioningValue:
        return g.ConditioningValue(arch=cond.arch, entries=[with_inputs(e, "Wan image to video", extras, CONCAT_KEY) for e in cond.entries])

    return {"positive": add(positive), "negative": add(negative), "latent": g.LatentValue(samples=torch.zeros(shape), arch=arch, fps=fps)}


def keyframes(ctx: g.Context, frames: int, width: int, height: int, layout: Any, start_image: g.ImageValue | None,
              end_image: g.ImageValue | None, guides: Any) -> dict[int, torch.Tensor]:
    """Pixel frame -> picture `[H, W, 3]` (fitted to width x height) of the start / end pictures and the keyframe guides."""
    from graft_core.video.guides import resolve

    keys: dict[int, torch.Tensor] = {}
    if start_image is not None:
        keys[0] = fit(start_image, width, height)
    if end_image is not None:
        keys[frames - 1] = fit(end_image, width, height)
    for n, m in enumerate(resolve(guides, frames, layout)):
        if m.role != "keyframe":
            raise g.UserError(f"frame guide {n + 1} is a {m.role} guide; Wan image to video takes keyframes only")
        if m.strength < 1.0:
            ctx.log.info("frame guide %d: strength %g is not used (Wan keeps a keyframe exactly)", n + 1, m.strength)
        for i in range(m.pixels.shape[0]):
            f = m.frame + i
            if f in keys:
                raise g.UserError(f"frame guide {n + 1}: frame {f} already has a picture")
            keys[f] = fit(g.ImageValue(m.pixels[i:i + 1]), width, height)
    return keys
