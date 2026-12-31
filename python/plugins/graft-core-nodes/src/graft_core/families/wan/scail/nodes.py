"""SCAIL-2 nodes: Load SCAIL-2 model and SCAIL-2 animate (reference picture, pose video, character masks and the
reference's CLIP features as the network's conditioning). Text (TextEncodeWan, family wan21), the Wan 2.1 VAE, Sampler
and video decode are the shared Wan ones; the pose video comes from a pose preprocessor (OpenPose (DWPose)) run on the
driving clip's frames.

Long clips go segment by segment as SCAIL-2's `generate` does (81 frames, 5 shared): each later segment's animate takes
the previous segment's decoded frames as `history` (its last `overlap` frames stay clean at the segment's start) and
`pose_start` = the previous one's + length - overlap; drop the first `overlap` frames of each later segment when joining."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.components.vae.registry import vae_for
from graft_core.families.wan import rules as R
from graft_core.families.wan.adapter import CLIP_KEY
from graft_core.families.wan.fun.nodes import fit_frames
from graft_core.families.wan.inspect import NotWan
from graft_core.families.wan.nodes import _clip_descriptor, clip_features, fit
from graft_core.families.wan.scail import loaders, masks
from graft_core.families.wan.scail.network import KEY
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.family.latent import latents_to_frames, shape_for
from graft_core.family.registry import find_family
from graft_core.loading.state_dict import WeightsFormatError
from graft_core.sampling.settings import with_inputs

ARCH = "wan21"
FPS = 16.0
SHIFT, CFG, STEPS = 3.0, 5.0, 40  # SCAIL-2 generate.py: UniPC, shift 3, guidance 5, 40 steps; empty negative prompt
MULTIPLE = 32  # sides: the pose tokens are at half the clip's token grid
MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8_e4m3fn": 1, "fp8_e5m2": 1, "int8": 1}

RULE = R.SCAIL2


@g.node(
    id="LoadScail2Model",
    was=["LoadScail"],
    version="1.1",
    title="Load SCAIL-2 model",
    category="loaders/diffusion-model",
    keywords=[
        "scail", "scail-2", "scail2", "character animation", "pose to video", "replace character", "wan animate", "UNETLoader",
        "load diffusion model", "diffusion model loader", "load unet", "unet",
    ],
    description="Load SCAIL-2 (character animation and replacement on Wan 2.1 14B) from a single file: fp16, scaled fp8, int8 / "
                "ConvRot int8, nvfp4 / mxfp8 mixes and GGUF stay as stored. Its DPO and relight LoRAs load with Load LoRA. Condition "
                "it with SCAIL-2 animate.",
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", f"{ARCH}.scail2")),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<wan21>")],
    device="cpu",
    cache="memory",
)
def load_scail(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    if weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"weight_dtype must be one of {WEIGHT_DTYPES}, memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = loaders.inspect(path)
    except (NotWan, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    cfg = info.config
    size = path.stat().st_size
    nbytes = size if weight_dtype == "auto" or info.base.gguf or info.base.quant else \
        int(size * _BYTES[weight_dtype] / _BYTES.get(info.base.storage, 2))
    block = {"kind": "flow", "prediction": "flow", "shift": {"mode": "shift", "shift": SHIFT}}
    desc = component(loaders.LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=ARCH,
                     nbytes=nbytes, sampling=block, compute_dtype="bf16", weight_dtype=weight_dtype, storage=info.base.storage,
                     memory_mode=memory_mode, options={"dim": cfg.dim, "ffn_dim": cfg.ffn_dim, "model_type": "scail2"})
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: SCAIL-2, %d blocks, width %d, mask channels %d, file storage %s%s; defaults: shift %g, %d steps, "
                 "CFG %g, %g fps", name, cfg.num_layers, cfg.dim, cfg.mask_dim, info.base.storage,
                 f" ({info.base.quant})" if info.base.quant else "", SHIFT, STEPS, CFG, FPS)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": handle(desc)}


def _mask_picture(mask: g.MaskValue) -> g.ImageValue:
    m = mask.tensor.float()
    m = m if m.ndim == 3 else m.reshape(-1, *m.shape[-2:])
    return g.ImageValue(m.unsqueeze(-1).expand(-1, -1, -1, 3))


def _fit_mask(mask: g.MaskValue, width: int, height: int) -> torch.Tensor:
    return fit(g.ImageValue(_mask_picture(mask).tensor[:1]), width, height)[..., 0]


@g.node(
    id="ScailAnimate",
    references=g.refs.slots(picture=["reference_image"]),
    version="1.1",
    title="SCAIL-2 animate",
    category="conditioning/video",
    keywords=["scail", "scail-2", "animate character", "pose to video", "dance", "motion transfer", "character replacement", "WanSCAILToVideo"],
    description="Conditioning for SCAIL-2 on both prompts: the character of reference_image moves as pose_frames shows (frames "
                "of the driving clip itself with driving_person, SCAIL-2's recommended way, or a pose render such as OpenPose "
                "(DWPose)). Masks tie the character to the motion: character_mask marks the character on the reference picture and "
                "driving_person the person on every driving frame (both from Remove background). Or wire colour-coded pictures, one "
                "colour per character: reference_mask and driving_mask (white background shows, black does not). Without a driving "
                "mask the drawn pose is used. replace: put the character into the driving clip instead of the driving clip's motion "
                "into the picture (pose_frames is the driving clip and driving_person the person to replace). Sides are multiples of 32.",
    inputs=[
        In("positive", "Conditioning<wan21>"),
        In("negative", "Conditioning<wan21>"),
        In("vae", "Vae<wan21>", label="VAE", requires=["encoder"]),
        In("reference_image", "Image"),
        In("pose_frames", "Image", description="The driving clip's frames (with driving_person) or pose pictures of it, one per frame; "
                                              "fewer than frames: the last one is held.", was=["pose_video"]),
        In("clip_vision", "ModelFile<clip_vision>", label="CLIP vision", widget=g.w.model("clip_vision"),
           description="CLIP ViT-H/14 (clip_vision_h): the reference picture's features."),
        In("character_mask", "Mask", optional=True, description="The character on the reference picture (from Remove background or a segmenter)."),
        In("driving_person", "Mask", optional=True, description="The person on each frame of the driving clip (from Remove background on its "
                                                                 "frames), when pose_frames is the clip itself."),
        In("reference_mask", "Image", optional=True, advanced=True, description="Colour-coded reference mask (overrides character_mask)."),
        In("driving_mask", "Image", optional=True, advanced=True,
           description="Colour-coded driving mask frames (overrides driving_person; default: the pose in blue)."),
        In("extra_references", "Image", optional=True, advanced=True,
           description="More pictures of the character(s) (other views), each with its mask in extra_masks or extra_reference_masks."),
        In("extra_masks", "Mask", optional=True, advanced=True, description="The character on each extra reference picture (as character_mask)."),
        In("extra_reference_masks", "Image", optional=True, advanced=True,
           description="Colour-coded masks of the extra reference pictures, one per picture (overrides extra_masks)."),
        In("history", "Image", optional=True, advanced=True,
           description="Long clips: the previous segment's decoded frames; its last overlap frames start this segment unchanged."),
        In("overlap", "Int", default=5, min=1, max=33, step=4, advanced=True, description="History frames shared with the previous segment (4n+1)."),
        In("pose_start", "Int", default=0, min=0, max=100000, advanced=True,
           description="First frame of pose_frames and its masks for this segment (long clips: previous pose_start + frames - overlap)."),
        In("replace", "Bool", default=False, description="Put the character into the driving clip, in place of its person."),
        In("width", "Int", default=832, min=64, max=4096, step=32),
        In("height", "Int", default=480, min=64, max=4096, step=32),
        In("frames", "Int", default=81, min=5, max=1025, step=4, description="Pixel frames (4n+1).", was=["length"]),
        In("batch", "Int", default=1, min=1, max=16, advanced=True),
    ],
    outputs=[Out("positive", "Conditioning<wan21>"), Out("negative", "Conditioning<wan21>"), Out("latent", "Latent<wan21>")],
    device="gpu",
    models=["vae", "clip_vision"],
)
def scail_animate(ctx: g.Context, *, positive: g.ConditioningValue, negative: g.ConditioningValue, vae: g.ModelHandle,
                  reference_image: g.ImageValue, pose_frames: g.ImageValue, clip_vision: g.ModelFileRef, replace: bool, width: int, height: int,
                  frames: int, batch: int, character_mask: g.MaskValue | None = None, driving_person: g.MaskValue | None = None,
                  reference_mask: g.ImageValue | None = None, driving_mask: g.ImageValue | None = None,
                  extra_references: g.ImageValue | None = None, extra_masks: g.MaskValue | None = None,
                  extra_reference_masks: g.ImageValue | None = None, history: g.ImageValue | None = None, overlap: int = 5,
                  pose_start: int = 0) -> dict:
    if vae.arch != ARCH:
        raise g.UserError(f"SCAIL-2 animate takes the Wan 2.1 VAE (Load VAE with family wan21), got {vae.arch}")
    if width % MULTIPLE or height % MULTIPLE:
        raise g.UserError(f"SCAIL-2 needs sides that are multiples of {MULTIPLE}, got {width}x{height}")
    if reference_mask is None and character_mask is None:
        raise g.UserError("SCAIL-2 needs to know where the character is on the reference picture: wire character_mask (for example "
                          "the mask of Remove background) or a colour-coded reference_mask")
    layout = find_family(ARCH).layout(ARCH)
    shape = tuple(shape_for(layout, batch=batch, width=width, height=height, frames=frames))
    latents = int(shape[2])
    frames = latents_to_frames(layout, latents)
    n = int(pose_frames.tensor.shape[0])
    if pose_start >= n:
        raise g.UserError(f"pose_start {pose_start} is past the pose video's {n} pictures")
    if overlap % 4 != 1:
        raise g.UserError(f"overlap must be 4n+1 frames (1, 5, 9, ...), got {overlap}")
    held = (overlap - 1) // 4 + 1  # latent frames of the history
    if history is not None and held >= latents:
        raise g.UserError(f"{overlap} history frames fill the whole {frames}-frame segment: raise frames or lower overlap")
    if extra_references is not None and extra_masks is None and extra_reference_masks is None:
        raise g.UserError("extra_references need their masks: wire extra_masks (one per picture) or colour-coded extra_reference_masks")
    if replace and driving_mask is None and driving_person is None:
        raise g.UserError("replace needs the person to replace: wire driving_person (the mask of Remove background on the driving clip's "
                          "frames) or a colour-coded driving_mask, and the driving clip's frames as pose_frames")
    drive_from = "driving_mask" if driving_mask is not None else "driving_person" if driving_person is not None else "the pose"
    if driving_mask is None and driving_person is not None:
        driving_mask = g.ImageValue(masks.from_mask(_mask_picture(driving_person).tensor[..., 0], shows=replace))
    if pose_start:
        pose_frames = g.ImageValue(pose_frames.tensor[pose_start:])
        driving_mask = None if driving_mask is None else g.ImageValue(driving_mask.tensor[min(pose_start, int(driving_mask.tensor.shape[0]) - 1):])
        n -= pose_start
    codec = vae_for(vae.descriptor)
    entry = ctx.models.materialize(vae)

    def encode(clip: torch.Tensor) -> torch.Tensor:  # [F, H, W, 3] in 0..1 -> [1, 16, T, h, w]
        with ctx.models.use(entry):
            return codec.encode(entry.module, clip.permute(3, 0, 1, 2).unsqueeze(0).contiguous(), check=ctx.check_cancelled).float().cpu()

    ref = fit(reference_image, width, height)
    pose = fit_frames(pose_frames, width, height, frames)
    half = F.interpolate(pose.permute(0, 3, 1, 2), scale_factor=0.5, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    if reference_mask is not None:
        ref_mask = fit(reference_mask, width, height)
    else:
        ref_mask = masks.from_mask(_fit_mask(character_mask, width, height), shows=not replace)
    if replace:
        ref = masks.cut_out(ref, ref_mask)
    drive = fit_frames(driving_mask, width, height, frames) if driving_mask is not None else masks.from_pose(pose)
    drive = F.interpolate(drive.permute(0, 3, 1, 2), scale_factor=0.5, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    scail = {
        "ref": encode(ref[None])[:, :, :1],
        "ref_mask": masks.latent(ref_mask[None]).unsqueeze(0),
        "pose": encode(half.clamp(0, 1))[:, :, :latents],
        "pose_mask": masks.latent(drive).unsqueeze(0)[:, :, :latents],
        "replace": bool(replace),
    }
    said = []
    if extra_references is not None:
        pics = extra_references.tensor
        k = int(pics.shape[0])
        given = extra_reference_masks.tensor if extra_reference_masks is not None else extra_masks.tensor
        if int(given.shape[0]) != k:
            raise g.UserError(f"{k} extra reference pictures need {k} masks, got {int(given.shape[0])}")
        exs, exms = [], []
        for i in range(k):  # each picture encoded alone, one latent frame each (as SCAIL-2)
            m = fit(g.ImageValue(given[i:i + 1]), width, height) if extra_reference_masks is not None else \
                masks.from_mask(_fit_mask(g.MaskValue(given[i:i + 1]), width, height), shows=not replace)
            pic = fit(g.ImageValue(pics[i:i + 1]), width, height)
            exs.append(encode((masks.cut_out(pic, m) if replace else pic)[None])[:, :, :1])
            exms.append(masks.latent(m[None]).unsqueeze(0))
        scail["extra"], scail["extra_mask"] = torch.cat(exs, dim=2), torch.cat(exms, dim=2)
        said.append(f"{k} extra reference{'s' if k > 1 else ''}")
    samples, noise_mask = torch.zeros(shape), None
    if history is not None:
        hist = encode(fit_frames(g.ImageValue(history.tensor[-overlap:]), width, height, overlap))[:, :, :held]
        scail["history"] = hist
        samples[:, :, :held] = hist
        noise_mask = torch.ones(1, 1, latents, int(shape[3]), int(shape[4]))
        noise_mask[:, :, :held] = 0.0  # the sampler keeps the history frames (the network sees them clean)
        said.append(f"{overlap} history frames ({held} latent)")
    if pose_start:
        said.append(f"pose from frame {pose_start}")
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    cv = ctx.models.materialize(handle(_clip_descriptor(ctx, clip_vision, device)))
    with ctx.models.use(cv, device=device), torch.inference_mode():
        clip = clip_features(cv.module, ref[None])
    extras: dict[str, Any] = {KEY: scail, CLIP_KEY: clip}
    ctx.log.info("SCAIL-2 %s: %d frames %dx%d (%d latent frames), pose video %d pictures%s, reference mask from %s, driving mask from %s%s",
                 "replacement" if replace else "animation", frames, width, height, latents, n, ", last held" if n < frames else "",
                 "reference_mask" if reference_mask is not None else "character_mask", drive_from,
                 "".join(f", {s}" for s in said))

    def add(cond: g.ConditioningValue) -> g.ConditioningValue:
        return g.ConditioningValue(arch=cond.arch, entries=[with_inputs(e, "SCAIL-2 animate", extras, KEY) for e in cond.entries])

    latent = g.LatentValue(samples=samples, arch=ARCH, fps=FPS) if noise_mask is None else \
        g.LatentValue(samples=samples, arch=ARCH, noise_mask=noise_mask, fps=FPS)
    return {"positive": add(positive), "negative": add(negative), "latent": latent}

