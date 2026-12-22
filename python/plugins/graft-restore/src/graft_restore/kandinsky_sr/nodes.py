"""Kandinsky ImageSR nodes: load a 2.0 or 2.0 Flash bundle folder, then clean up (x1) or upscale (x2, x4) pictures in one step.

Kandinsky ImageSR 2.0 (kandinskylab, MIT) is a prompt-free one-step flow model on FLUX.1 VAE latents: the bicubic-upscaled
picture is encoded, one transformer pass predicts the flow from it to a sharp picture, and the latent moves by t times that
flow. "creativity" picks t (higher = more new detail). 2.0 (4B) works in overlapping 1024 px tiles; Flash (2B, a compressed
copy with neighbourhood attention) corrects the whole picture's latent at once and fixes its colours against the input.
"""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out
from graft_core.toolkit.family import vae_for
from graft_core.toolkit.images import rgb_of
from graft_core.toolkit.sampling import unread_settings

from graft_restore.kandinsky_sr import config as C, loaders, pipeline

MODEL = f"Model<{loaders.ARCH}>"
VAE = "Vae<flux1>"
DECODE_BYTES_PER_PIXEL = 128 * 9 * 2  # the KL decoder's peak maps (graft_core's estimate) in bf16

g.arch_spec(loaders.ARCH, "Kandinsky ImageSR", latent={"channels": 16, "downscale": 8})
g.category_label("restore/kandinsky-imagesr", "Kandinsky ImageSR")
g.category_label("loaders/restore", "Restoration models")
_FILES = ["transformer/diffusion_pytorch_model.safetensors"]
g.model_rule("diffusion_model", arch=loaders.ARCH, subtype="flash", folder=True, files=_FILES,
             description="Kandinsky ImageSR 2.0 Flash bundle (2B one-step picture upscaler)",
             tensors=[{"name": "transformer/bridge.weight"}, {"name": "transformer/time_embed_table"},
                      {"name": "transformer/visual_transformer_blocks.0.self_attention.qkv.weight"}])
g.model_rule("diffusion_model", arch=loaders.ARCH, subtype="base", folder=True, files=_FILES,
             description="Kandinsky ImageSR 2.0 bundle (4B one-step picture upscaler)",
             tensors=[{"name": "transformer/time_embed_table"}, {"name": "transformer/visual_transformer_blocks.0.visual_modulation_table"},
                      {"name": "transformer/visual_transformer_blocks.0.self_attention.to_query.weight"}])
_INDEX = ("model_index.json", 477, "30b0f0c5820935680b243b3b1e388cc57db06f2cfa2d41f091ebcb99b29bbab7")
for _id, _title, _repo, _rev, _config, _weights in (
        ("kandinsky-imagesr-2.0-flash", "Kandinsky ImageSR 2.0 Flash (2B, bf16)", "kandinskylab/Kandinsky-ImageSR-2.0-Flash",
         "18fa6a871d88c80bc02c92cfe36e8d8eaf98bff6", (2346, "4e42214c8fc8bf9e7f6a394a28148d3a375089e03c7c1810d1b72ee8713e1837"),
         (4072936632, "c58b7ff67398e69290cf7a99c0eb0b2955d84a8af682067e45e2045579739b06")),
        ("kandinsky-imagesr-2.0", "Kandinsky ImageSR 2.0 (4B, bf16)", "kandinskylab/Kandinsky-ImageSR-2.0",
         "8282a763d733ca85c05ec239f0b8056b8248c0bd", (737, "6ea93df1a9e2279ca858862bbe1b03b1c3fa4568c1c26961022005b0b550bf9f"),
         (7929931224, "ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af"))):
    g.declare_model(id=_id, title=_title, kind="diffusion_model", arch=loaders.ARCH, folder=True,
                    license={"name": "mit", "url": f"https://huggingface.co/{_repo}"},
                    huggingface={"repo": _repo, "revision": _rev, "patterns": ["model_index.json", "transformer/*"]},
                    files=[dict(zip(("path", "size", "sha256"), _INDEX)),
                           {"path": "transformer/config.json", "size": _config[0], "sha256": _config[1]},
                           {"path": "transformer/diffusion_pytorch_model.safetensors", "size": _weights[0], "sha256": _weights[1]}])


@g.node(
    id="LoadKandinskyImageSR",
    version="1.0",
    title="Load Kandinsky ImageSR",
    category="loaders/restore",
    keywords=[
        "kandinsky", "imagesr", "image sr", "upscale", "super resolution", "flash", "one step", "enhance", "load diffusion model",
        "UNETLoader",
    ],
    description="Read a Kandinsky ImageSR bundle folder (model_index.json and transformer/): 2.0 (4B) or 2.0 Flash (2B), told "
                "apart by the transformer's tensors. auto computes in bf16 on a GPU (the release's precision) and fp32 on a "
                "CPU-only machine.",
    inputs=[
        In("folder", "ModelDir<diffusion_model>", label="Model folder", widget=g.w.model("diffusion_model", loaders.ARCH)),
        In("dtype", "String", default="auto", choices=["auto", *loaders.DTYPES], advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("model", MODEL)],
    device="cpu",
    cache="memory",
)
def load_kandinsky_imagesr(ctx: g.Context, *, folder, dtype, residency: str = "auto") -> dict:
    descriptor = g.with_residency(loaders.describe(folder, dtype), residency)
    c = descriptor["config"]
    ctx.log.info("%s: Kandinsky ImageSR %s, %d blocks x %d, compute %s", descriptor["name"], descriptor["variant"], len(c["heads"]),
                 c["dim"], descriptor["dtype"])
    return {"model": g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=loaders.ARCH)}


def _vae_fns(entry, vae: g.ModelHandle, check):
    """Encode / decode in the release's latent scaling (mean x 0.3611, no shift), through the core KL VAE's own calls."""
    impl = vae_for(vae.descriptor)
    cfg = entry.module.config
    offset = float(getattr(cfg, "shift_factor", None) or 0.0) * float(cfg.scaling_factor)

    def encode(pixels: torch.Tensor) -> torch.Tensor:
        return impl.encode(entry.module, pixels.float(), check=check) + offset

    def decode(latent: torch.Tensor) -> torch.Tensor:
        return impl.decode(entry.module, latent.float().cpu() - offset, check=check)

    return encode, decode


@g.node(
    id="KandinskyImageSRUpscale",
    version="1.0",
    title="Kandinsky ImageSR upscale",
    category="restore/kandinsky-imagesr",
    keywords=["kandinsky", "imagesr", "upscale", "super resolution", "enhance", "detail", "restore", "4x", "2x", "one step"],
    description="Clean up (x1) or upscale (x2, x4) pictures in one step with Kandinsky ImageSR 2.0 or 2.0 Flash and the FLUX.1 "
                "VAE. creativity 0-8 picks how much new detail the model may invent (4 = the release's default). 2.0 works in "
                "overlapping 1024 px tiles; Flash corrects the whole picture at once and keeps the input's colours.",
    inputs=[
        In("model", MODEL), In("vae", VAE, label="VAE", requires=["encoder"]), In("image", "Image"),
        In("scale", "String", default="x4", choices=["x1", "x2", "x4"], description="x1 cleans the picture at its size."),
        In("creativity", "Int", default=4, min=0, max=8,
           description="0 keeps closest to the input, 8 adds the most detail (the flow time t of the release's tables)."),
        In("tile", "Int", default=C.TILE, min=256, max=4096, step=64, advanced=True,
           description="Flash: the VAE's patch side in output px. 2.0 always works in 1024 px tiles (its tables were made for "
                       "them) and takes only 1024 here."),
        In("overlap", "Float", default=C.OVERLAP, min=0.0, max=0.75, step=0.05, advanced=True,
           description="Share of a tile (2.0) or VAE patch (Flash) that overlaps the next one, blended with a Hann window."),
    ],
    outputs=[Out("image", "Image")],
    device="gpu", models=["model", "vae"], chain=True,
    cache="disk",
)
def kandinsky_imagesr_upscale(ctx: g.Context, *, model, vae, image, scale, creativity, tile, overlap) -> dict:
    unread_settings(ctx, model, vae)
    cfg = C.SRConfig.from_json(model.descriptor["config"])
    factor = int(str(scale).lstrip("x"))
    try:
        t, row = C.timestep(cfg, factor, int(creativity))
    except ValueError as err:
        raise g.UserError(str(err)) from err
    tile, overlap = int(tile), float(overlap)
    if not cfg.flash and tile != C.TILE:
        raise g.UserError(f"Kandinsky ImageSR 2.0 works only in {C.TILE} px tiles (its baked tables were made for 128 x 128 latents); "
                          f"set tile to {C.TILE}, or use Flash for other patch sizes")
    if vae.descriptor.get("latent_channels", 16) != C.LATENT:
        raise g.UserError("Kandinsky ImageSR needs the 16-channel FLUX.1 VAE")
    frames = rgb_of(image).float()
    d_entry, v_entry = ctx.models.materialize(model), ctx.models.materialize(vae)
    side = C.TILE if not cfg.flash else tile
    workspace = side * side * DECODE_BYTES_PER_PIXEL + (1 << 30)
    encode, decode = _vae_fns(v_entry, vae, ctx.check_cancelled)
    results = []
    with ctx.models.use(d_entry, v_entry, workspace=workspace):
        net = d_entry.module

        def predict(latent: torch.Tensor) -> torch.Tensor:
            return net(latent, row, check=ctx.check_cancelled).float().cpu()

        for i in range(frames.shape[0]):
            ctx.check_cancelled()
            picture = frames[i:i + 1].permute(0, 3, 1, 2)

            def step(done: int, total: int, i=i) -> None:
                ctx.progress(i * total + done, frames.shape[0] * total, "Kandinsky ImageSR")

            if cfg.flash:
                out = pipeline.flash(predict, encode, decode, picture, factor, t, side, overlap, step)
            else:
                out = pipeline.tiled(predict, encode, decode, picture, factor, t, overlap, step)
            results.append(out[0].permute(1, 2, 0).clamp(0, 1))
    out = torch.stack(results)
    ctx.log.info("Kandinsky ImageSR %s x%d, creativity %d (t = %g): %d picture(s) %dx%d -> %dx%d", model.descriptor.get("variant", ""), factor,
                 int(creativity), t, out.shape[0], frames.shape[2], frames.shape[1], out.shape[2], out.shape[1])
    return {"image": g.ImageValue(out.contiguous())}
