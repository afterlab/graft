"""Kandinsky 6.0 VSR 2.0 nodes: load the bundle (SR transformer, latent upscaler bank) and its KVAE, then upscale a video
x2, x2.25 or x4.

Kandinsky 6.0 VSR 2.0 (kandinskylab, MIT) is tiled diffusion in the latent space of the Kandinsky video VAE: the latent of
the frame is cut into tiles, a latent upscaler enlarges each to 512 x 512, 512 x 768 or 768 x 512 output px, and a 1.41B
text-free transformer with sparse (nabla) attention, distilled with pi-Flow, refines it in two evaluations.
"""

from __future__ import annotations

import math

import graft as g
import torch
from graft import In, Out
from graft_core.toolkit.sampling import unread_settings

from graft_restore.kandinsky_vsr import config as C, loaders, piflow, pipeline

MODEL = f"Model<{loaders.ARCH}>"
UPSCALER = f"Model<{loaders.UPSCALER_ARCH}>"
VAE = f"Model<{loaders.VAE_ARCH}>"

g.arch_spec(loaders.ARCH, "Kandinsky VSR", latent={"channels": 64, "downscale": 16})
g.arch_spec(loaders.UPSCALER_ARCH, "Kandinsky VSR latent upscaler")
g.arch_spec(loaders.VAE_ARCH, "Kandinsky VSR VAE (KVAE)")
g.category_label("restore/kandinsky-vsr", "Kandinsky VSR")
g.model_rule("diffusion_model", arch=loaders.ARCH, folder=True, files=[C.TRANSFORMER, C.UPSCALER],
             description="Kandinsky 6.0 VSR bundle (SR transformer and x2 / x4 latent upscalers)",
             tensors=[{"name": "transformer/pooled_bias"}, {"name": "transformer/visual_transformer_blocks.0.self_attention.to_query.weight"},
                      {"name": "latent_upscaler/_models.*"}])
g.model_rule("vae", arch=loaders.VAE_ARCH, folder=True, files=[C.VAE], description="Kandinsky 6.0 video VAE (KVAE, 16x / 4x, 64 channels)",
             tensors=[{"name": "vae/decoder.conv_in.conv.weight", "shape": [-1, 64, 3, 3, 3]},
                      {"name": "vae/encoder.down.1.downsample.temporal_conv.0.conv.weight"}, {"name": "vae/decoder.norm_out.conv_y.weight"}])
_LICENSE = {"name": "mit", "url": "https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"}
g.declare_model(
    id="kandinsky-vsr-2.0", title="Kandinsky 6.0 VSR 2.0 (transformer and latent upscalers, bf16)", kind="diffusion_model", arch=loaders.ARCH,
    folder=True, license=_LICENSE, needs=["kandinsky-vsr-2.0-vae"],
    huggingface={"repo": "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers", "revision": "8e0e442f31ddb946d5249da15f4d4ab1eff3bbb4",
                 "patterns": ["model_index.json", "scheduler/*", "transformer/*", "latent_upscaler/*"]},
    files=[{"path": "model_index.json", "size": 359, "sha256": "74ab5c1f007a9cb73d11745d1b0562b71ba44d02cb3c5f6f6724fd7168248d74"},
           {"path": "scheduler/scheduler_config.json", "size": 231, "sha256": "87ee87edb6683c2044bca8776d40fd8d3ee55f03e4b5a347f01b0f79d05fb99f"},
           {"path": "transformer/config.json", "size": 1214, "sha256": "9771f94254e0772531d2dec4ce7eb5781a883733d0be79dc1f6e18ff2f8e9509"},
           {"path": C.TRANSFORMER, "size": 3187645192, "sha256": "e7213abb92ce6bfb9546dd6294465eece61eabaaa8df48883ceb3631662b739c"},
           {"path": "latent_upscaler/config.json", "size": 2258, "sha256": "a459869598068c6f075c19b9fbb8ebaf62b24b8db848d49640949eaa3726f636"},
           {"path": C.UPSCALER, "size": 7308101968, "sha256": "ee43faf02cda418cf368a9c391e27f90045b440d16088ad0c3d1a04b763dcd91"}])
g.declare_model(
    id="kandinsky-vsr-2.0-vae", title="Kandinsky 6.0 VSR video VAE (KVAE, bf16)", kind="vae", arch=loaders.VAE_ARCH, folder=True,
    license={"name": "mit", "url": "https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF"},
    huggingface={"repo": "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF", "revision": "5932d05392420b67c1dac144d74212c442f0079e",
                 "patterns": ["vae/*"]},
    files=[{"path": "vae/config.json", "size": 569, "sha256": "48e9f4a5f8e911d6abf37126d46de0527e9b32c97df150b0eed046bbeb5d6f9c"},
           {"path": C.VAE, "size": 3477800286, "sha256": "76460024619d6be1618bea3d676b0164f597106f0a518cae306f71b66433266e"}])


@g.node(
    id="LoadKandinskyVSR",
    version="1.0",
    title="Load Kandinsky VSR",
    category="loaders/restore",
    keywords=["kandinsky", "vsr", "video upscale", "video super resolution", "kvae", "latent upscaler", "load diffusion model",
              "UNETLoader"],
    description="Read the Kandinsky 6.0 VSR bundle folder (transformer/, latent_upscaler/, scheduler/) and its video VAE (the "
                "KVAE folder; empty: the bundle's own vae/). auto computes in bf16 on a GPU (the release's precision) and fp32 "
                "on a CPU-only machine.",
    inputs=[
        In("folder", "ModelDir<diffusion_model>", label="Model folder", widget=g.w.model("diffusion_model", loaders.ARCH)),
        In("vae", "ModelDir<vae>", label="VAE folder", optional=True, widget=g.w.model("vae", loaders.VAE_ARCH),
           description="The KVAE folder (vae/diffusion_pytorch_model.safetensors); empty: the bundle's vae/."),
        In("dtype", "String", default="auto", choices=["auto", *loaders.DTYPES], advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("model", MODEL), Out("upscaler", UPSCALER, label="Latent upscaler"), Out("vae", VAE, label="VAE")],
    device="cpu",
    cache="memory",
)
def load_kandinsky_vsr(ctx: g.Context, *, folder, vae=None, dtype, residency: str = "auto") -> dict:
    found = {k: g.with_residency(d, residency) for k, d in loaders.describe(folder, vae, dtype).items()}
    c, u = found["model"]["config"], found["upscaler"]["config"]
    ctx.log.info("%s: Kandinsky VSR, %d blocks x %d, latent upscalers %s, compute %s", found["model"]["name"], c["blocks"], c["dim"],
                 "/".join(f"x{s}" for s in u["scales"]), found["model"]["dtype"])
    return {name: g.ModelHandle(descriptor=d, key=d["key"], arch=d["arch"]) for name, d in found.items()}


# Card memory one call needs beyond the weights, measured on the 24 GB card in bf16 (5 s at 24 fps, x2, 512 x 768 tiles: encode 1.2 GB,
# transformer 2.4 GB, decode 7.3 GB), per px or token and with a margin; float32 doubles it.
ENCODE_BYTES_PER_PX = 6 << 10  # a padded input px, 8-frame segments
DECODE_BYTES_PER_PX = 19 << 10  # an output px of a tile, 4-frame segments
TOKEN_BYTES = 56 << 10  # a token of a tile (latent px x latent frames)
UPSCALE_BYTES = 1 << 30


def _card_is_full(err: Exception) -> bool:
    """Whether the card ran out of memory, not the computer."""
    return g.is_out_of_memory(err) and not isinstance(err, MemoryError) and "can't allocate memory" not in str(err)


@g.node(
    id="KandinskyVSRUpscaleVideo",
    version="1.0",
    title="Kandinsky VSR upscale video",
    category="restore/kandinsky-vsr",
    keywords=["kandinsky", "vsr", "video upscale", "video super resolution", "2x", "4x", "2.25x", "detail", "enhance video"],
    description="Upscale a video clip x2, x2.25 or x4 with Kandinsky 6.0 VSR 2.0: the frame's latent is cut into overlapping "
                "tiles, each enlarged by the latent upscaler, refined by the transformer in two steps, decoded and blended "
                "back. Long clips run in windows of frames cross-faded into each other. Frame rate and sound are kept.",
    inputs=[
        In("model", MODEL), In("upscaler", UPSCALER, label="Latent upscaler"), In("vae", VAE, label="VAE"), In("video", "Video"),
        In("scale", "String", default="x2", choices=list(C.SCALES),
           description="x2.25 enlarges the frames 1.125x (bilinear) before the x2 model, as the release does."),
        In("seed", "Seed", default=g.seed("fixed", 42), widget=g.w.seed()),
        In("tile", "String", default="auto", choices=["auto", "512x512", "768x512", "512x768"], advanced=True,
           description="Output size (width x height) of the tiles the transformer refines; auto: the trained one closest to the "
                       "frame's shape."),
        In("overlap", "Float", default=C.OVERLAP, min=0.0, max=0.75, step=0.05, advanced=True,
           description="Least share of a tile that overlaps its neighbour, blended with a Hann window (the release's 0.2)."),
        In("window", "Int", default=C.WINDOW, min=5, max=509, step=4, advanced=True,
           description="Frames per window (the release ran 121, 5 s at 24 fps); a longer clip runs window by window."),
        In("window_overlap", "Int", default=8, min=0, max=64, advanced=True, label="Window overlap",
           description="Frames two windows share, cross-faded."),
    ],
    outputs=[Out("video", "Video")],
    device="gpu", models=["model", "upscaler", "vae"], chain=True,
    cache="disk",
)
def kandinsky_vsr_upscale_video(ctx: g.Context, *, model, upscaler, vae, video, scale, seed, tile, overlap, window, window_overlap) -> dict:
    unread_settings(ctx, model, upscaler, vae)
    if video.frames is None:
        raise g.UserError("this video is not loaded into memory; load its frames first (Load video)")
    frames = video.frames
    frames = (frames.float() / 255.0 if frames.dtype == torch.uint8 else frames.float())[..., :3]
    try:
        p = pipeline.plan(frames.shape[1], frames.shape[2], str(scale), str(tile), float(overlap))
    except (KeyError, ValueError) as err:
        raise g.UserError(f"Kandinsky VSR: {err}") from err
    if p.scale not in upscaler.descriptor["config"]["scales"]:
        raise g.UserError(f"this latent upscaler bank has no x{p.scale} model")
    cfg = C.DiTConfig.from_json(model.descriptor["config"])
    pf = C.PiflowConfig.from_json(model.descriptor["piflow"])
    sched = piflow.schedule(pf)
    scaling = float(vae.descriptor["config"]["scaling"])
    d_entry, u_entry, v_entry = (ctx.models.materialize(h) for h in (model, upscaler, vae))
    dtypes = {k: loaders.DTYPES[h.descriptor["dtype"]] for k, h in (("model", model), ("upscaler", upscaler), ("vae", vae))}
    whole = [True]
    wide = {k: 2 if dt == torch.float32 else 1 for k, dt in dtypes.items()}
    th, tw = p.tile_out
    latent_frames = (min(frames.shape[0], int(window)) + C.TEMPORAL - 2) // C.TEMPORAL + 1
    encode_ws = p.ph * p.pw * ENCODE_BYTES_PER_PX * wide["vae"]
    decode_ws = th * tw * DECODE_BYTES_PER_PX * wide["vae"]
    dit_ws = (th // C.SPATIAL) * (tw // C.SPATIAL) * latent_frames * TOKEN_BYTES * wide["model"]

    def encode(x: torch.Tensor) -> list[torch.Tensor]:
        with ctx.models.use(v_entry, workspace=encode_ws):
            net = v_entry.module
            dev = g.module_device(net)

            def one(part: torch.Tensor) -> torch.Tensor:
                return net.encode(part.to(dev, dtypes["vae"]), ctx.check_cancelled) * scaling

            if whole[0]:
                try:
                    return pipeline.encode_tiles(x, p, one, True)
                except Exception as err:
                    if not _card_is_full(err):
                        raise
                whole[0] = False
                ctx.check_cancelled()
                ctx.log.warning("Kandinsky VSR: the whole %dx%d frame does not fit the card in the VAE: encoding it in %d parts", p.pw, p.ph,
                                len(p.tiles))
            return pipeline.encode_tiles(x, p, one, False)

    def upscale(z: torch.Tensor, s: int) -> torch.Tensor:
        with ctx.models.use(u_entry, workspace=UPSCALE_BYTES * wide["upscaler"]):
            net = u_entry.module
            return net(z.to(g.module_device(net), dtypes["upscaler"]), s)

    def refine(z: torch.Tensor, index: int, tick) -> torch.Tensor:
        with ctx.models.use(d_entry, workspace=dit_ws):
            net = d_entry.module
            dev = g.module_device(net)
            lq = z.permute(0, 2, 3, 4, 1).to(dev, dtypes["model"])
            noise = ctx.noise(int(seed) + index, tuple(lq.shape)).to(dev, dtypes["model"])
            x = math.sqrt(1 - cfg.lq_noise ** 2) * lq + cfg.lq_noise * noise
            for i in range(len(sched.raw)):
                ctx.check_cancelled()
                t = sched.timestep(i, pf.train_steps).to(dev).expand(x.shape[0])
                x = piflow.step(pf, sched, i, net(x, t, ctx.check_cancelled), x)
                tick()
            return x.permute(0, 4, 1, 2, 3)

    def decode(z: torch.Tensor) -> torch.Tensor:
        with ctx.models.use(v_entry, workspace=decode_ws):
            net = v_entry.module
            return net.decode(z.to(g.module_device(net), dtypes["vae"]) / scaling, ctx.check_cancelled)

    out = pipeline.run(frames, p, window=int(window), window_overlap=min(int(window_overlap), int(window) - 1), nfe=len(sched.raw),
                       encode=encode, upscale=upscale, refine=refine, decode=decode, check=ctx.check_cancelled,
                       progress=lambda done, total: ctx.progress(done, total, "Kandinsky VSR"))
    ctx.log.info("Kandinsky VSR %s: %d frames %dx%d -> %dx%d, %d tiles of %dx%d, %d window(s)", scale, frames.shape[0], frames.shape[2],
                 frames.shape[1], out.shape[2], out.shape[1], len(p.tiles), p.tile_out[1], p.tile_out[0],
                 len(pipeline.windows(frames.shape[0], int(window), min(int(window_overlap), int(window) - 1))))
    return {"video": g.VideoValue(frames=out.contiguous(), fps=video.fps, audio=video.audio, fps_num=video.fps_num, fps_den=video.fps_den)}
