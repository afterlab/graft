"""RemoveBackground: BiRefNet background removal and matting."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_core.image.tensors import compute_device, rgb_of
from graft_detect import birefnet_model as bm

# The general BiRefNet (MIT) for Remove background, at the commit its hash was taken from. The release's file is called
# model.safetensors in every BiRefNet repo, so it is installed under a name that says what it is.
g.declare_model(id="birefnet", title="BiRefNet (background removal, general)", kind="matting", arch="birefnet",
                license={"name": "mit", "url": "https://huggingface.co/ZhengPeng7/BiRefNet"},
                huggingface={"repo": "ZhengPeng7/BiRefNet", "revision": "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"},
                files=[{"path": "BiRefNet.safetensors", "size": 444473596, "sha256": "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154",
                        "url": "https://huggingface.co/ZhengPeng7/BiRefNet/resolve/e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4/model.safetensors"}])


def _load(ctx: g.Context, model: g.ModelFileRef, residency: str):
    """The cached network (fp16 on a GPU, fp32 on the CPU)."""
    from graft_core.loading.state_dict import open_state_dict

    path = Path(ctx.resolve_model(model))
    device = compute_device(ctx)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    def load() -> torch.nn.Module:
        return bm.build_birefnet(open_state_dict(path), model.name or path.name, device=torch.device("cpu"), dtype=dtype)

    entry = ctx.models.get(f"graft.detect.birefnet:{model.sha256 or path}:{dtype}", arch="birefnet", label=model.name or path.name, load=load,
                           residency=residency)
    return entry, device, dtype


@g.node(
    id="RemoveBackground",
    version="1.0",
    title="Remove background",
    category="detail/detect",
    keywords=["birefnet", "remove background", "rembg", "background removal", "matting", "matte", "cutout", "transparent", "alpha", "salient object"],
    description="Cut the subject out of a picture with BiRefNet. `mask` mode gives a hard mask (probability above `threshold`); `matte` mode keeps the "
                "soft alpha, with hair-level detail from the matting and high-resolution files. The Mask is the alpha channel: feed it to Save Image's "
                "alpha input for a transparent PNG. With `refine_foreground` the Image output has the colours of the old background taken out of "
                "the edges (straight, not premultiplied); otherwise it is the input picture. Use `resolution` 1024 for the general and matting "
                "files and 2048 for the high-resolution file.",
    inputs=[
        In("image", "Image"),
        In("model", "ModelFile<matting>", label="BiRefNet", widget=g.w.model("matting")),
        In("mode", "String", default="matte", choices=["mask", "matte"], description="mask: hard edge at the threshold. matte: soft alpha."),
        In("threshold", "Float", default=0.5, min=0.0, max=1.0, step=0.01, widget=g.w.slider(), description="The cut-off of `mask` mode; `matte` ignores it."),
        In("refine_foreground", "Bool", default=False, description="Replace the edge colours with an estimate of the foreground so a new background shows no halo."),
        In("resolution", "Int", default=1024, min=256, max=4096, step=32, advanced=True,
           description="The side the network sees (a multiple of 32). The result is scaled back to the picture's size."),
        g.residency_input(),
    ],
    outputs=[Out("mask", "Mask"), Out("image", "Image")],
    device="gpu", models=["model"],
    cache="memory",
)
def remove_background(ctx: g.Context, *, image, model, mode, threshold, refine_foreground, resolution=1024, residency: str = "auto") -> dict:
    frames = rgb_of(image)
    side = max(32, int(round(resolution / 32)) * 32)
    entry, device, dtype = _load(ctx, model, residency)
    masks, colours = [], []
    with ctx.models.use(entry, device=device):
        for i in range(frames.shape[0]):
            ctx.check_cancelled()
            alpha = bm.predict(entry.module, frames[i], side, device, dtype)
            if mode == "mask":
                alpha = (alpha > threshold).float()
            masks.append(alpha.cpu())
            if refine_foreground:
                colours.append(bm.estimate_foreground(frames[i].to(device), alpha).cpu())
            ctx.log.info("BiRefNet: frame %d/%d, %.1f%% foreground", i + 1, frames.shape[0], 100.0 * float(alpha.mean()))
    out_image = torch.stack(colours) if refine_foreground else frames
    return {"mask": g.MaskValue(torch.stack(masks)), "image": g.ImageValue(out_image)}
