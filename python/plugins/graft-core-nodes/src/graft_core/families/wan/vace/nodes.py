"""Wan VACE nodes: Load Wan VACE model (Wan 2.1 VACE 1.3B / 14B and the Wan 2.2 VACE Fun A14B experts: the network with
its VACE branch, attached at the network's patch points), Wan VACE (reference pictures and a control video as the VACE context of both
prompts) and Wan VACE trim references (drops the reference frames from the sampled latent). Text, VAE (family wan21),
Sampler and video decode are the shared Wan ones.

Reference and control modes only: the context's mask is all ones over the clip (every frame is generated) and zero on
the reference frames; there is no mask input, so the masked inpaint and outpaint modes of VACE are not exposed."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.components.vae.registry import vae_for
from graft_core.families.wan import config as C
from graft_core.families.wan.fun.nodes import fit_frames
from graft_core.families.wan.inspect import NotWan
from graft_core.families.wan.nodes import fit
from graft_core.families.wan.vace import loaders
from graft_core.families.wan.vace import patch as P
from graft_core.families.wan.vace.network import MASK_CHANNELS
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.family.latent import latents_to_frames, shape_for
from graft_core.family.registry import find_family
from graft_core.latent.value import with_samples
from graft_core.loading.state_dict import WeightsFormatError
from graft_core.sampling.settings import with_inputs

ARCH = "wan21"
FPS = 16.0
MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
FITS = ["pad", "crop"]
MAX_REFS = 4
# Wan 2.1 VACE (Wan-Video/Wan2.1 generate.py, ali-vilab/VACE vace_wan_inference.py): UniPC, shift 16, guide 5, 50 steps.
# Wan 2.2 VACE Fun A14B (VideoX-Fun examples/wan2.2_vace_fun, config/wan2.2/wan_civitai_t2v.yaml): Flow (Euler), shift 12,
# guide 5, 50 steps, expert boundary 0.875.
WAN21 = {"shift": 16.0, "cfg": 5.0, "steps": 50, "sampler": "uni_pc"}
A14B = {"shift": 12.0, "cfg": 5.0, "steps": 50, "sampler": "euler", "boundary": 0.875}
_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8_e4m3fn": 1, "fp8_e5m2": 1, "int8": 1}


def sampling_block(role: str | None) -> dict:
    d = A14B if role else WAN21
    block: dict[str, Any] = {"kind": "flow", "prediction": "flow", "shift": {"mode": "shift", "shift": d["shift"]}}
    if role:
        block["experts"] = [{"role": "high", "from_t": 1.0, "until_t": A14B["boundary"], "cfg": A14B["cfg"]},
                            {"role": "low", "from_t": A14B["boundary"], "until_t": 0.0, "cfg": A14B["cfg"]}]
    return block


@g.node(
    id="LoadWanVaceModel",
    was=["LoadWanVace"],
    version="1.1",
    title="Load Wan VACE model",
    category="loaders/diffusion-model",
    keywords=[
        "vace", "wan vace", "wan2.1 vace", "wan2.2 vace fun", "vace fun", "reference to video", "control video", "UNETLoader",
        "WanVaceToVideo", "load diffusion model", "diffusion model loader", "load unet", "unet",
    ],
    description="Load a Wan VACE file: Wan 2.1 VACE 1.3B or 14B, or a Wan 2.2 VACE Fun A14B expert (wire the high-noise one to "
                "the Sampler's model and the low-noise one to model_2). The Wan network and its VACE branch come from the same "
                "file. Quantised files and GGUF stay as stored. Condition it "
                "with Wan VACE (reference pictures, a control video).",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ("wan21.vace1_3b", "wan21.vace14b", "wan21.vace_a14b"))),
        In("expert", "String", default="auto", choices=C.CHOICES,
           description="auto: a Wan 2.2 A14B expert when the file name says high_noise / low_noise (or Wan 2.2), else Wan 2.1."),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the network's plain linear weights (auto: as the file). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_wan_vace(ctx: g.Context, *, file: g.ModelFileRef, expert: str, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    if expert not in C.CHOICES or weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"expert must be one of {C.CHOICES}, weight_dtype one of {WEIGHT_DTYPES}, memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = loaders.inspect(path)
    except (loaders.NotVace, NotWan, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    cfg, base = info.base.config, info.base
    role = C.expert_role(name, expert)
    title = "Wan 2.2 VACE Fun A14B" if role else f"Wan 2.1 VACE {'1.3B' if cfg.dim < 4096 else '14B'}"
    size = path.stat().st_size
    nbytes = size if weight_dtype == "auto" or base.gguf or base.quant else int(size * _BYTES[weight_dtype] / _BYTES.get(base.storage, 2))
    identity = file_identity(file, path)
    desc = component(loaders.LOADER, "transformer", ref=file, path=path, identity=identity, dtype=weight_dtype, arch=ARCH, nbytes=nbytes,
                     sampling=sampling_block(role), compute_dtype="bf16", weight_dtype=weight_dtype, storage=base.storage,
                     memory_mode=memory_mode,
                     options={"expert": role, "dim": cfg.dim, "ffn_dim": cfg.ffn_dim, "model_type": cfg.model_type, "vace": True})
    desc = g.with_residency(desc, residency)
    d = A14B if role else WAN21
    layers = info.config.layers
    ctx.log.info("transformer %s: %s%s, %d blocks, width %d; VACE branch %d blocks (hints after blocks %s), context %d channels; "
                 "file storage %s%s; defaults: shift %g, %d steps, CFG %g, %s, %g fps", name, title, f" {role}-noise expert" if role else "",
                 cfg.num_layers, cfg.dim, len(layers), ", ".join(map(str, layers)), info.config.in_dim, base.storage,
                 f" ({base.quant})" if base.quant else "", d["shift"], d["steps"], d["cfg"], d["sampler"], FPS)
    if role == "low":
        ctx.log.info("this is the low-noise expert: wire it to the Sampler's model_2 and the high-noise expert to model")
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": handle(desc)}


# Stays: sizes are cut with int(), the resize has no antialiasing and only the pasted picture is clamped (the reference's prepare_source).
def fit_pad(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """`[H, W, 3]` in 0..1 scaled to fit width x height, centred on white (the reference's `prepare_source`)."""
    x = image[..., :3].float().permute(2, 0, 1)[None]
    h, w = x.shape[-2:]
    scale = min(height / h, width / w)
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)[0]
    canvas = torch.ones(3, height, width)
    top, left = (height - nh) // 2, (width - nw) // 2
    canvas[:, top:top + nh, left:left + nw] = x.clamp(0, 1)
    return canvas.permute(1, 2, 0).contiguous()


@g.node(
    id="WanVace",
    references=g.refs.slots(picture=["reference_image"], batch=True, most={"picture": 4},
                            size=g.refs.sized("ImageScale", set={"mode": "to_size", "pad": True, "pad_color": "#ffffff"}, take=["width", "height"])),
    version="1.1",
    title="Wan VACE",
    category="conditioning/video",
    keywords=["WanVaceToVideo", "vace", "reference to video", "subject reference", "control video", "pose video", "depth video",
              "video to video", "wan vace"],
    description="The VACE context for a Wan VACE model (Load Wan VACE model), on both prompts. reference_image: pictures whose "
                "subject, character or style the clip takes (every picture of the batch is one reference, up to 4). "
                "control_frames: control frames (pose, depth, lines, gray scale, a layout ... one picture per frame) the clip "
                "follows. Either, both or neither. The latent is the clip to sample with one latent frame per reference "
                "before it: after sampling, Wan VACE trim references drops them. Chain the node to stack contexts.",
    type_params={"A": g.arch()},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>"),
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("control_frames", "Image", optional=True,
           description="Control frames, scaled to cover the size and centre-cropped; fewer than frames: the rest is gray (no control).", was=["control_video"]),
        In("reference_image", "Image", optional=True, description="Reference pictures (a batch: one reference each)."),
        In("width", "Int", default=832, min=32, max=4096, step=16),
        In("height", "Int", default=480, min=32, max=4096, step=16),
        In("frames", "Int", default=81, min=1, max=1025, step=4, description="Pixel frames (4n+1).", was=["length"]),
        In("batch", "Int", default=1, min=1, max=16, advanced=True),
        In("strength", "Float", default=1.0, min=0.0, max=4.0, step=0.05, widget=g.w.slider(),
           description="Scale of the VACE hints (the reference's context scale)."),
        In("reference_fit", "String", default="pad", choices=FITS, advanced=True,
           description="pad: the whole picture on white, as the reference does; crop: cover the size and centre-crop."),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>"), Out("latent", "Latent<A>")],
    device="gpu",
    models=["vae"],
)
def wan_vace(ctx: g.Context, *, positive: g.ConditioningValue, negative: g.ConditioningValue, vae: g.ModelHandle, width: int, height: int,
             frames: int, batch: int, strength: float, reference_fit: str = "pad", control_frames: g.ImageValue | None = None,
             reference_image: g.ImageValue | None = None) -> dict:
    if vae.arch != ARCH:
        raise g.UserError(f"Wan VACE takes the Wan 2.1 VAE (Load VAE with family wan21), got {vae.arch}")
    if reference_fit not in FITS:
        raise g.UserError(f"reference_fit must be one of {FITS}, got {reference_fit!r}")
    layout = find_family(ARCH).layout(ARCH)
    mult = layout.pixel_multiple
    if width % mult or height % mult:
        raise g.UserError(f"Wan VACE needs sides that are multiples of {mult}, got {width}x{height}")
    shape = tuple(shape_for(layout, batch=batch, width=width, height=height, frames=frames))
    latents, lh, lw = (int(n) for n in shape[2:])
    asked, frames = frames, latents_to_frames(layout, latents)
    if frames != asked:
        ctx.log.info("%d frames rounded down to %d (4n+1)", asked, frames)
    refs = 0 if reference_image is None else int(reference_image.tensor.shape[0])
    if refs > MAX_REFS:
        raise g.UserError(f"Wan VACE takes up to {MAX_REFS} reference pictures, got {refs}")
    prior = [items for e in positive.entries if (items := (e.extras or {}).get(P.KEY))]
    if prior and int(prior[0][-1]["refs"]) != refs:
        raise g.UserError(f"the conditioning already has a Wan VACE context with {prior[0][-1]['refs']} reference pictures; chained "
                          f"Wan VACE nodes need the same number (this one has {refs})")
    codec = vae_for(vae.descriptor)
    entry = ctx.models.materialize(vae)

    def encode(clip: torch.Tensor) -> torch.Tensor:  # [F, H, W, 3] in 0..1 -> [1, 16, T, h, w]
        with ctx.models.use(entry):
            return codec.encode(entry.module, clip.permute(3, 0, 1, 2).unsqueeze(0).contiguous(), check=ctx.check_cancelled).float().cpu()

    # mask = 1 everywhere (no inpainting): the inactive video is gray (0 in the VAE's -1..1 range), the reactive one the control.
    gray = encode(torch.full((frames, height, width, 3), 0.5))[:, :, :latents]
    said = []
    if control_frames is not None:
        n = int(control_frames.tensor.shape[0])
        clip = torch.full((frames, height, width, 3), 0.5)
        clip[:min(n, frames)] = fit_frames(control_frames, width, height, min(n, frames))
        reactive = encode(clip)[:, :, :latents]
        del clip
        said.append(f"control video ({n} pictures{', the rest gray' if n < frames else ''})")
    else:
        reactive = gray
    video = torch.cat([gray, reactive], dim=1)
    mask = torch.ones(1, MASK_CHANNELS, latents, lh, lw)
    if refs:
        pics = reference_image.tensor
        ref_lat = []
        for i in range(refs):
            pic = fit_pad(pics[i], width, height) if reference_fit == "pad" else _crop(pics[i], width, height)
            ref_lat.append(encode(pic[None])[:, :, :1])
        ref_lat = torch.cat(ref_lat, dim=2)
        video = torch.cat([torch.cat([ref_lat, torch.zeros_like(ref_lat)], dim=1), video], dim=2)
        mask = torch.cat([torch.zeros(1, MASK_CHANNELS, refs, lh, lw), mask], dim=2)
        said.append(f"{refs} reference picture{'s' if refs > 1 else ''} ({reference_fit})")
    context = torch.cat([video, mask], dim=1).contiguous()
    ctx.log.info("Wan VACE: %s; strength %g; %d frames %dx%d (%d latent frames%s)", ", ".join(said) or "nothing (text to video)",
                 strength, frames, width, height, latents, f" + {refs} reference frames, trim them after sampling" if refs else "")
    item = {"context": context, "strength": float(strength), "refs": refs}

    def add(cond: g.ConditioningValue) -> g.ConditioningValue:
        def one(e: Any) -> Any:
            return with_inputs(e, "Wan VACE", {P.KEY: [*((e.extras or {}).get(P.KEY) or []), item]})

        return g.ConditioningValue(arch=cond.arch, entries=[one(e) for e in cond.entries])

    samples = torch.zeros(shape[0], shape[1], refs + latents, lh, lw)
    return {"positive": add(positive), "negative": add(negative), "latent": g.LatentValue(samples=samples, arch=ARCH, fps=FPS)}


def _crop(picture: torch.Tensor, width: int, height: int) -> torch.Tensor:
    return fit(g.ImageValue(tensor=picture[None]), width, height)


@g.node(
    id="WanVaceTrimLatent",
    version="1.0",
    title="Wan VACE trim references",
    category="latent/video",
    keywords=["TrimVideoLatent", "vace", "trim latent", "drop reference frames", "wan"],
    description="Drop the reference pictures' latent frames that Wan VACE puts before the clip, so VAE decode video gives only "
                "the generated frames. Takes the positive conditioning of the same Wan VACE node (no references: unchanged).",
    type_params={"A": g.arch()},
    inputs=[In("latent", "Latent<A>"), In("positive", "Conditioning<A>")],
    outputs=[Out("latent", "Latent<A>")],
    device="cpu",
)
def wan_vace_trim_latent(ctx: g.Context, *, latent: g.LatentValue, positive: g.ConditioningValue) -> dict:
    items = next(((e.extras or {})[P.KEY] for e in positive.entries if (e.extras or {}).get(P.KEY)), None)
    if items is None:
        raise g.UserError("the positive conditioning is not from Wan VACE")
    n = int(items[-1]["refs"])
    if n == 0:
        return {"latent": latent}
    s = latent.samples
    if s.ndim != 5 or s.shape[2] <= n:
        raise g.UserError(f"expected a video latent longer than {n} frames, got {tuple(s.shape)}")
    mask = latent.noise_mask[:, :, n:] if latent.noise_mask is not None and latent.noise_mask.ndim == 5 else latent.noise_mask
    ctx.log.info("dropped %d reference frame%s", n, "s" if n > 1 else "")
    return {"latent": with_samples(latent, s[:, :, n:].contiguous(), noise_mask=mask, fps=latent.fps or FPS)}
