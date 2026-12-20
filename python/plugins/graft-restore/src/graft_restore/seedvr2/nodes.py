"""SeedVR2 nodes: load the transformer and the VAE, then restore and upscale images or video clips in one step.

SeedVR2 (ByteDance-Seed, Apache-2.0) is a one-step diffusion restorer: the low-quality input, resized to the target
size, is encoded by its causal video VAE and conditions a window-attention transformer (3B or 7B) that predicts the clean
latent from noise in a single Euler step; the result is decoded and its colours are pulled back to the input's.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import graft as g
import torch
from graft import In, Out
from graft_core.toolkit.images import rgb_of
from graft_core.toolkit.sampling import unread_settings

from graft_restore.seedvr2 import loaders, pipeline

MODEL = "Model<seedvr2>"
VAE = "Model<seedvr2_vae>"

g.arch_spec("seedvr2", "SeedVR2", latent={"channels": 16, "downscale": 8})
g.arch_spec("seedvr2_vae", "SeedVR2 VAE", latent={"channels": 16, "downscale": 8})
g.category_label("restore/seedvr2", "SeedVR2")
g.category_label("loaders/restore", "Restoration models")
_DIT = [{"name": "vid_in.proj.weight", "shape": [-1, 132]}, {"name": "emb_in.proj_out.weight"}, {"name": "txt_in.weight", "shape": [-1, 5120]}]
g.model_rule("diffusion_model", arch="seedvr2", subtype="3b", description="SeedVR2 3B transformer (one-step restoration)",
             tensors=[*_DIT, {"name": "vid_out_norm.weight"}, {"name": "blocks.0.mlp.vid.proj_in_gate.weight"}])
g.model_rule("diffusion_model", arch="seedvr2", subtype="7b", description="SeedVR2 7B transformer (one-step restoration)",
             tensors=[*_DIT, {"name": "blocks.0.mlp.vid.proj_in.bias"}])
g.model_rule("vae", arch="seedvr2", description="SeedVR2 causal video VAE",
             tensors=[{"name": "decoder.conv_in.weight", "shape": [-1, 16, 3, 3, 3]}, {"name": "encoder.conv_in.weight", "shape": [-1, 3, 3, 3, 3]},
                      {"name": "decoder.up_blocks.0.upsamplers.0.upscale_conv.weight"}])
_REPO, _REV = "Comfy-Org/SeedVR2", "a31b4bb015e3c4c5e0f518cfbe071c808e3929ce"
_LICENSE = {"name": "apache-2.0", "url": "https://huggingface.co/ByteDance-Seed/SeedVR2-3B"}
for _id, _title, _kind, _path, _size, _sha in (
        ("seedvr2-3b-fp8", "SeedVR2 3B (fp8)", "diffusion_model", "diffusion_models/seedvr2_3b_fp8_e4m3fn.safetensors", 3392794232,
         "a0226eaa2c3e6f47ae5ce83225120f16479da890ced1a3bc32b1a14619787914"),
        ("seedvr2-3b-fp16", "SeedVR2 3B (fp16)", "diffusion_model", "diffusion_models/seedvr2_3b_fp16.safetensors", 6784268336,
         "98669fd2c06df5eca88baf68cd5c478775c8e61fc110e598c52b350145ea2660"),
        ("seedvr2-7b-fp8", "SeedVR2 7B (fp8)", "diffusion_model", "diffusion_models/seedvr2_7b_fp8_e4m3fn.safetensors", 8240979248,
         "5065e77d647dd553d9090a81e20d6de590d931a61df79d785e008433926ee418"),
        ("seedvr2-7b-sharp-fp8", "SeedVR2 7B sharp (fp8)", "diffusion_model", "diffusion_models/seedvr2_7b_sharp_fp8_e4m3fn.safetensors", 8240979248,
         "7602c5f70868d28e7730035e4e9d745b05d661c8f0a7eb758e63f9c8603596ef"),
        ("seedvr2-vae", "SeedVR2 video VAE (fp16)", "vae", "vae/ema_vae_fp16.safetensors", 501324814,
         "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1")):
    g.declare_model(id=_id, title=_title, kind=_kind, arch="seedvr2", license=_LICENSE,
                    huggingface={"repo": _REPO, "revision": _REV, "patterns": [_path]}, files=[{"path": _path, "size": _size, "sha256": _sha}])


@g.node(
    id="LoadSeedVR2Model",
    version="1.0",
    title="Load SeedVR2 model",
    category="loaders/restore",
    keywords=[
        "seedvr2", "seedvr", "upscale", "video upscale", "restoration", "super resolution", "one step", "load diffusion model",
        "UNETLoader",
    ],
    description="Read a SeedVR2 transformer (3B, 7B or 7B sharp) from a single-file checkpoint that carries the release's text "
                "embeddings. fp8, int8 and fp4 files keep their storage; auto computes in bf16 on a GPU and fp32 on a CPU-only "
                "machine.",
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", "seedvr2")),
        In("dtype", "String", default="auto", choices=["auto", *loaders.DTYPES], advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("model", MODEL)],
    device="cpu",
    cache="memory",
)
def load_seedvr2_model(ctx: g.Context, *, file, dtype, residency: str = "auto") -> dict:
    path = Path(ctx.resolve_model(file))
    descriptor = g.with_residency(loaders.describe_dit(path, ref=file, dtype=dtype), residency)
    c = descriptor["config"]
    ctx.log.info("%s: SeedVR2 %s, %d blocks x %d (%d heads), compute %s", path.name, descriptor["variant"], c["num_layers"], c["dim"],
                 c["heads"], descriptor["dtype"])
    return {"model": g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=loaders.ARCH)}


@g.node(
    id="LoadSeedVR2VAE",
    version="1.0",
    title="Load SeedVR2 VAE",
    category="loaders/restore",
    keywords=["seedvr2", "video vae", "causal vae"],
    description="Read the SeedVR2 causal video VAE (8x spatial, 4x temporal, 16 channels). auto computes in bf16 on a GPU "
                "(the release's precision) and fp32 on a CPU-only machine.",
    inputs=[
        In("file", "ModelFile<vae>", widget=g.w.model("vae", "seedvr2")),
        In("dtype", "String", default="auto", choices=["auto", *loaders.DTYPES], advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("vae", VAE)],
    device="cpu",
    cache="memory",
)
def load_seedvr2_vae(ctx: g.Context, *, file, dtype, residency: str = "auto") -> dict:
    path = Path(ctx.resolve_model(file))
    descriptor = g.with_residency(loaders.describe_vae(path, ref=file, dtype=dtype), residency)
    ctx.log.info("%s: SeedVR2 VAE, compute %s", path.name, descriptor["dtype"])
    return {"vae": g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=loaders.VAE_ARCH)}


def _common_inputs() -> list[In]:
    return [
        In("scale", "Float", default=2.0, min=0.25, max=8.0, step=0.05, description="Output size as a multiple of the input (when resolution is 0)."),
        In("resolution", "Int", default=0, min=0, max=8192, step=16,
           description="Short side of the output in px, aspect kept (0 = use scale)."),
        In("seed", "Seed", default=g.seed("fixed", 42), widget=g.w.seed()),
        In("color_fix", "String", default="wavelet", choices=list(pipeline.COLOR_FIX), label="Color fix",
           description="wavelet: keep the input's low-frequency colours under the restored detail (the release's); adain: match "
                       "each channel's mean and spread; none: the model's colours."),
        In("tile_size", "Int", default=1024, min=0, max=8192, step=64, advanced=True,
           description="VAE tile size in output px for large frames (0 = no tiling). Frames up to this size are processed whole; "
                       "smaller tiles are taken when the card cannot hold this size."),
        In("tile_overlap", "Int", default=128, min=0, max=1024, step=16, advanced=True, description="Overlap of VAE tiles in px."),
        In("input_noise", "Float", default=0.0, min=0.0, max=1.0, step=0.01, advanced=True,
           description="Noise mixed into the encoded input before the step (0 = the release; a little can soften heavy artefacts)."),
        In("cfg", "Float", default=1.0, min=0.0, max=10.0, step=0.1, label="CFG", advanced=True,
           description="Classifier-free guidance against the release's negative embedding (1 = off, one transformer pass).", was=["guidance"]),
    ]


def _run(ctx: g.Context, model, vae, frames: torch.Tensor, *, scale, resolution, seed, color_fix, tile_size, tile_overlap, input_noise,
         cfg, index: int) -> torch.Tensor:
    """One clip `[F, H, W, 3]` 0..1 -> restored at the target size."""
    th, tw = pipeline.target_size(frames.shape[1], frames.shape[2], float(scale), int(resolution))
    resized = pipeline.resize(frames.float(), th, tw)
    d_entry, v_entry = ctx.models.materialize(model), ctx.models.materialize(vae)
    itemsize = loaders.DTYPES[vae.descriptor["dtype"]].itemsize
    fits = getattr(ctx.models, "fits", None)
    asked = int(tile_size) if 0 < int(tile_size) < max(th, tw) else 0
    tile = asked if fits is None else pipeline.fit_tile(th, tw, frames.shape[0], asked, lambda size: fits(size, v_entry), itemsize)
    if tile != asked and index == 0:
        ctx.log.info("a %dx%d frame%s does not fit this card in %s: the VAE runs in %d px tiles", tw, th, "" if frames.shape[0] == 1 else " batch",
                     f"{asked} px tiles" if asked else "one piece", tile)
    base = int(seed) + 7919 * index
    salt = {"sample": 0, "vae": 1, "input": 2}

    def noise(shape, purpose):
        return ctx.noise(base + salt[purpose], shape)

    work = pipeline.workspace(min(th, tile or th), min(tw, tile or tw), pipeline.pad_frames(frames.shape[0]), itemsize)

    @contextmanager
    def stage(name: str):  # one network at a time: the transformer may leave the card for the decode
        ctx.check_cancelled()
        entry = d_entry if name == "transformer" else v_entry
        with ctx.models.use(entry, workspace=0 if entry is d_entry else work):
            yield entry.module

    out = pipeline.restore(stage, resized, noise=noise, guidance=float(cfg), input_noise=float(input_noise), tile=tile,
                           overlap=min(int(tile_overlap), tile // 2))
    return pipeline.color_fix(out, resized, color_fix)


@g.node(
    id="SeedVR2Upscale",
    version="1.1",
    title="SeedVR2 upscale image",
    category="restore/seedvr2",
    keywords=["seedvr2", "upscale", "super resolution", "restore", "enhance", "detail", "one step", "sharpen"],
    description="Restore and upscale images with SeedVR2 in one step: each image is resized to the target size (scale, or "
                "the short side in px), encoded, cleaned by the transformer and decoded, then its colours are fixed against the "
                "resized input. Each image of a batch is a separate one-frame clip.",
    inputs=[In("model", MODEL), In("vae", VAE), In("image", "Image"), *_common_inputs()],
    outputs=[Out("image", "Image")],
    device="gpu", models=["model", "vae"], chain=True,
    cache="disk",
)
def seedvr2_upscale(ctx: g.Context, *, model, vae, image, scale, resolution, seed, color_fix, tile_size, tile_overlap, input_noise,
                    cfg) -> dict:
    unread_settings(ctx, model, vae)
    frames = rgb_of(image)
    results = []
    for i in range(frames.shape[0]):
        ctx.check_cancelled()
        results.append(_run(ctx, model, vae, frames[i:i + 1], scale=scale, resolution=resolution, seed=seed, color_fix=color_fix,
                            tile_size=tile_size, tile_overlap=tile_overlap, input_noise=input_noise, cfg=cfg, index=i)[0])
        ctx.progress(i + 1, frames.shape[0], "SeedVR2")
    out = torch.stack(results)
    ctx.log.info("SeedVR2 %s: %d image(s) %dx%d -> %dx%d", model.descriptor.get("variant", ""), out.shape[0], frames.shape[2], frames.shape[1],
                 out.shape[2], out.shape[1])
    return {"image": g.ImageValue(out)}


def _batches(total: int, size: int, overlap: int) -> list[tuple[int, int]]:
    if total <= size:
        return [(0, total)]
    step = max(1, size - overlap)
    starts = list(range(0, total - overlap, step))
    spans = [(s, min(s + size, total)) for s in starts]
    if spans[-1][1] < total:
        spans.append((total - size, total))
    return spans


@g.node(
    id="SeedVR2UpscaleVideo",
    version="1.1",
    title="SeedVR2 upscale video",
    category="restore/seedvr2",
    keywords=["seedvr2", "video upscale", "video super resolution", "video restore", "enhance video", "temporal"],
    description="Restore and upscale a video clip with SeedVR2 in one step per batch of frames: frames are processed in "
                "batches of batch_frames (the transformer's temporal windows span 4 latent frames, about 16 frames), "
                "consecutive batches overlap by overlap frames and are cross-faded there. Frame rate and audio are kept.",
    inputs=[In("model", MODEL), In("vae", VAE), In("video", "Video"), *_common_inputs(),
            In("batch_frames", "Int", default=33, min=1, max=1025, step=4,
               description="Frames per batch, best 1 + a multiple of 4 (others are padded); more frames = more temporal "
                           "consistency and more memory."),
            In("overlap", "Int", default=4, min=0, max=64, description="Frames shared by consecutive batches, cross-faded.")],
    outputs=[Out("video", "Video")],
    device="gpu", models=["model", "vae"], chain=True,
    cache="disk",
)
def seedvr2_upscale_video(ctx: g.Context, *, model, vae, video, scale, resolution, seed, color_fix, tile_size, tile_overlap, input_noise,
                          cfg, batch_frames, overlap) -> dict:
    unread_settings(ctx, model, vae)
    if video.frames is None:
        raise g.UserError("this video is not loaded into memory; load its frames first (Load video)")
    frames = video.frames.float()[..., :3]
    total = frames.shape[0]
    overlap = min(int(overlap), max(int(batch_frames) - 1, 0))
    spans = _batches(total, int(batch_frames), overlap)
    out = None
    weight = None
    for i, (a, b) in enumerate(spans):
        ctx.check_cancelled()
        clip = _run(ctx, model, vae, frames[a:b], scale=scale, resolution=resolution, seed=seed, color_fix=color_fix, tile_size=tile_size,
                    tile_overlap=tile_overlap, input_noise=input_noise, cfg=cfg, index=i)
        if out is None:
            out = torch.zeros(total, *clip.shape[1:])
            weight = torch.zeros(total, 1, 1, 1)
        w = torch.ones(b - a)
        if i > 0 and overlap:
            prev_end = spans[i - 1][1]
            k = max(0, prev_end - a)
            if k:
                w[:k] = torch.arange(1, k + 1, dtype=torch.float32) / (k + 1)
        if i + 1 < len(spans) and overlap:
            k = max(0, b - spans[i + 1][0])
            if k:
                w[-k:] = torch.minimum(w[-k:], torch.arange(k, 0, -1, dtype=torch.float32) / (k + 1))
        out[a:b] += clip * w[:, None, None, None]
        weight[a:b] += w[:, None, None, None]
        ctx.progress(i + 1, len(spans), "SeedVR2 video")
    out = out / weight.clamp_min(1e-8)
    ctx.log.info("SeedVR2 %s: %d frames %dx%d -> %dx%d in %d batch(es)", model.descriptor.get("variant", ""), total, frames.shape[2],
                 frames.shape[1], out.shape[2], out.shape[1], len(spans))
    return {"video": g.VideoValue(frames=out.contiguous(), fps=video.fps, audio=video.audio, fps_num=video.fps_num, fps_den=video.fps_den)}
