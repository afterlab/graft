"""RelayVSR nodes: load the reference model and the decoder, then upscale a video 4x or 2x in one streaming pass.

RelayVSR (kopperx/RelayVSR, Apache-2.0; the native x2 model is lightx2v/RelayVSR_X2) pairs a one-step Wan 2.2 TI2V-5B
reference model, run on sparse frames, with a small decoder that reconstructs every frame from the frame itself, its
predecessor and the two nearest references. The scale is fixed by the files: x4 or x2.
"""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out
from graft_core.toolkit.sampling import unread_settings

from graft_restore.relayvsr import loaders, pipeline
from graft_restore.relayvsr.config import WanConfig

MODEL = "Model<relayvsr>"
DECODER = "Model<relayvsr_decoder>"
FILE_ARCH = "wan22.relayvsr"  # a child of wan22: the core Wan rule claims the repackaged files as wan22, and the picker still finds them

g.arch_spec("relayvsr", "RelayVSR")
g.arch_spec(FILE_ARCH, "RelayVSR reference model (Wan 2.2 TI2V-5B)", parent="wan22")
g.arch_spec(loaders.FLASH_ARCH, "RelayVSR decoder")
g.category_label("restore/relayvsr", "RelayVSR")
for _scale, _cin in (("x4", 768), ("x2", 192)):
    g.model_rule("diffusion_model", arch=FILE_ARCH, subtype=_scale, description=f"RelayVSR {_scale} reference model (Wan 2.2 TI2V-5B)",
                 tensors=[{"name": "lq_proj_in.conv1.weight", "shape": [-1, _cin, 1, 1]}, {"name": "patch_embedding.weight", "shape": [-1, 48, 1, 2, 2]}])
    g.model_rule("diffusion_model", arch=FILE_ARCH, subtype=_scale, description=f"RelayVSR {_scale} reference model (release, diffusers names)",
                 tensors=[{"name": "lq_proj.conv1.weight", "shape": [-1, _cin, 1, 1]}, {"name": "condition_embedder.time_proj.weight"}])
g.model_rule("vae", arch=loaders.FLASH_ARCH, description="RelayVSR decoder (Flash)",
             tensors=[{"name": "backbone.blocks.0.attention.condition_key.weight"}, {"name": "lr_encoder.layers.0.weight", "shape": [-1, 3, 3, 3]},
                      {"name": "residual_projection.weight"}])
_REPO, _REV = "Comfy-Org/RelayVSR", "202c35eb0a5bb64b7017d5a09ea9acea87b7a081"
_LICENSE = {"name": "apache-2.0", "url": "https://huggingface.co/kopper/RelayVSR"}
for _id, _title, _kind, _arch, _path, _size, _sha in (
        ("relayvsr-x4-int8", "RelayVSR x4 reference model (int8)", "diffusion_model", FILE_ARCH, "diffusion_models/relayvsr_x4_int8_convrot.safetensors",
         5164179952, "21303b3c5f9ab4e1fd3fe00df5dd2e0b343f0cf2e3d269e03a9872000a313a2e"),
        ("relayvsr-x4-decoder", "RelayVSR x4 decoder", "vae", loaders.FLASH_ARCH, "vae/relayvsr_flash_vae_x4_fp32.safetensors",
         127759784, "7b8b8c99275fd5c4501b0589cc7b4c4506456a5df83160ef4e207e147b30f714"),
        ("relayvsr-x2-int8", "RelayVSR x2 reference model (int8)", "diffusion_model", FILE_ARCH, "diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors",
         5163295248, "240e75e0c17cf2845d559b25254a230ff7458f81449d7a8c5e7e3fb8275c7b3c"),
        ("relayvsr-x2-decoder", "RelayVSR x2 decoder", "vae", loaders.FLASH_ARCH, "vae/relayvsr_flash_vae_x2_fp32.safetensors",
         127759464, "b5bb0339acb5b52545911ea29a51b4c5b805776a779222b5a14591571f42e21c")):
    g.declare_model(id=_id, title=_title, kind=_kind, arch=_arch, license=_LICENSE,
                    huggingface={"repo": _REPO, "revision": _REV, "patterns": [_path]}, files=[{"path": _path, "size": _size, "sha256": _sha}])


@g.node(
    id="LoadRelayVSRModel",
    version="1.0",
    title="Load RelayVSR model",
    category="loaders/restore",
    keywords=["relayvsr", "video upscale", "video super resolution", "wan", "streaming", "4x", "2x", "load diffusion model", "UNETLoader"],
    description="Read the RelayVSR reference model (Wan 2.2 TI2V-5B adapted for super-resolution, x4 or x2) from a single file "
                "that carries its prompt embedding. int8 files keep their storage; auto computes in bf16 on a GPU and fp32 on a "
                "CPU-only machine.",
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", FILE_ARCH)),
        In("dtype", "String", default="auto", choices=["auto", *loaders.DTYPES], advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("model", MODEL)],
    device="cpu",
    cache="memory",
)
def load_relayvsr_model(ctx: g.Context, *, file, dtype, residency: str = "auto") -> dict:
    path = Path(ctx.resolve_model(file))
    descriptor = g.with_residency(loaders.describe_wan(path, ref=file, dtype=dtype), residency)
    c = descriptor["config"]
    ctx.log.info("%s: RelayVSR x%d reference model, %d blocks x %d, compute %s", path.name, descriptor["scale"], c["layers"], c["dim"],
                 descriptor["dtype"])
    return {"model": g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=loaders.ARCH)}


@g.node(
    id="LoadRelayVSRDecoder",
    version="1.0",
    title="Load RelayVSR decoder",
    category="loaders/restore",
    keywords=["relayvsr", "flash", "video upscale", "decoder"],
    description="Read the RelayVSR decoder (the small streaming network, x4 or x2 as its file says). auto computes in bf16 on a "
                "GPU (the release's precision) and fp32 on a CPU-only machine.",
    inputs=[
        In("file", "ModelFile<vae>", widget=g.w.model("vae", loaders.FLASH_ARCH)),
        In("dtype", "String", default="auto", choices=["auto", *loaders.DTYPES], advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("decoder", DECODER)],
    device="cpu",
    cache="memory",
)
def load_relayvsr_decoder(ctx: g.Context, *, file, dtype, residency: str = "auto") -> dict:
    path = Path(ctx.resolve_model(file))
    descriptor = g.with_residency(loaders.describe_flash(path, ref=file, dtype=dtype), residency)
    ctx.log.info("%s: RelayVSR x%d decoder, compute %s", path.name, descriptor["scale"], descriptor["dtype"])
    return {"decoder": g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=loaders.FLASH_ARCH)}


def _card_is_full(err: Exception) -> bool:
    """Whether the card ran out of memory, not the computer."""
    return g.is_out_of_memory(err) and not isinstance(err, MemoryError) and "can't allocate memory" not in str(err)


def keep_detail(frames: torch.Tensor, out: torch.Tensor, detail: float) -> torch.Tensor:
    """The bicubic upscale of every frame plus `detail` times what the decoder added to it (the decoder's own base, ComfyUI's VSRDecode
    detail), eight frames at a time."""
    th, tw = out.shape[1:3]
    for i in range(0, out.shape[0], 8):
        base = F.interpolate(frames[i:i + 8].to(out.device, out.dtype).permute(0, 3, 1, 2), size=(th, tw), mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
        out[i:i + 8] = (base + detail * (out[i:i + 8] - base)).clamp(0, 1)
    return out


@g.node(
    id="RelayVSRUpscaleVideo",
    version="1.2",
    title="RelayVSR upscale video",
    category="restore/relayvsr",
    keywords=["relayvsr", "video upscale", "video super resolution", "4x", "2x", "flicker", "temporal", "streaming"],
    description="Upscale a video clip 4x or 2x (as the model files are) with RelayVSR in one streaming pass: the reference model "
                "makes one reference frame every window - 1 frames and at the last frame, the decoder reconstructs every frame "
                "between two references from the frame and its predecessor. scale resizes the result below the native factor. "
                "Frame rate and audio are kept.",
    inputs=[
        In("model", MODEL), In("decoder", DECODER), In("video", "Video"),
        In("window", "Int", default=16, min=2, max=128, description="Frames from one reference to the next, both included (the release's "
           "16 = a reference every 15 frames); larger leaves more frames to the decoder alone."),
        In("blend_frames", "Int", default=4, min=0, max=32, label="Window blend", advanced=True,
           description="Frames after each reference over which the old detail fades into the new one, so that texture does not jump "
                       "there (0 = off, as the release).", was=["blend"]),
        In("seed", "Seed", default=g.seed("fixed", 42), widget=g.w.seed()),
        In("scale", "Float", default=0.0, min=0.0, max=4.0, step=0.05, advanced=True,
           description="Output size as a multiple of the input, at most the model's native factor (0 = native: 4 or 2)."),
        In("detail", "Float", default=1.0, min=0.0, max=1.0, step=0.01, advanced=True,
           description="How much of the detail the decoder adds to the bicubic upscale of each frame is kept (1 = all, as the release)."),
    ],
    outputs=[Out("video", "Video")],
    device="gpu", models=["model", "decoder"], chain=True,
    cache="disk",
)
def relayvsr_upscale_video(ctx: g.Context, *, model, decoder, video, window, blend_frames, seed, scale, detail=1.0) -> dict:
    unread_settings(ctx, model, decoder)
    if video.frames is None:
        raise g.UserError("this video is not loaded into memory; load its frames first (Load video)")
    native = int(model.descriptor.get("scale", 4))
    if int(decoder.descriptor.get("scale", 4)) != native:
        raise g.UserError(f"the RelayVSR model is x{native} but the decoder is x{decoder.descriptor.get('scale')}: load the matching pair")
    if float(scale) and float(scale) > native:
        raise g.UserError(f"scale {scale} is above this model's native x{native}")
    frames = video.frames
    frames = (frames.float() / 255.0 if frames.dtype == torch.uint8 else frames.float())[..., :3]
    total = frames.shape[0]
    w_entry, f_entry = ctx.models.materialize(model), ctx.models.materialize(decoder)

    h, w = frames.shape[1:3]
    stride = WanConfig.from_json(model.descriptor["config"]).stride

    def run(part: tuple[int, int] | None) -> torch.Tensor:
        steps = total * (len(pipeline.parts(h, w, stride, part)) if part else 1)

        def on_frame(i: int) -> None:
            ctx.check_cancelled()
            ctx.progress(i + 1, steps, "RelayVSR")

        with ctx.models.use(w_entry, f_entry):
            wan, flash = w_entry.module, f_entry.module
            return pipeline.upscale(wan, flash, frames, window=int(window), noise=lambda k, shape: ctx.noise(int(seed) + k, shape),
                                    prompt=wan.prompt, device=wan.head.modulation.device, on_frame=on_frame, blend=int(blend_frames), part=part)

    # The whole frame first, always: its result is the better one, and only a try tells whether it fits. The host's retry holds part of the models
    # on the card; when that runs out too, the next try streams every block. Parts come after both.
    tries = [None, None, *pipeline.part_sizes(h, w, stride)] if ctx.oom_retry else [None]
    for n, part in enumerate(tries, 1):
        if part:
            ctx.log.warning("RelayVSR: the frame needs more memory than the card has free: upscaling it in %d overlapping parts of %dx%d",
                            len(pipeline.parts(h, w, stride, part)), min(part[1] * stride, w), min(part[0] * stride, h))
        try:
            out = run(part)
            break
        except Exception as err:
            if n == len(tries) or not _card_is_full(err):
                raise
        ctx.check_cancelled()  # out here the failed try's tensors are gone
    if float(detail) < 1.0:
        out = keep_detail(frames, out, float(detail))
    if float(scale) and float(scale) != native:
        th, tw = max(1, round(frames.shape[1] * float(scale))), max(1, round(frames.shape[2] * float(scale)))
        out = torch.cat([F.interpolate(c.permute(0, 3, 1, 2), size=(th, tw), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
                         .permute(0, 2, 3, 1) for c in out.split(8)])
    ctx.log.info("RelayVSR x%d: %d frames %dx%d -> %dx%d (window %d)", native, total, frames.shape[2], frames.shape[1], out.shape[2],
                 out.shape[1], int(window))
    return {"video": g.VideoValue(frames=out.contiguous(), fps=video.fps, audio=video.audio, fps_num=video.fps_num, fps_den=video.fps_den)}
