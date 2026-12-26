"""LoadConditioning: a prompt that was encoded once and stored in a file, so its text encoder is not needed."""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_core.loading.state_dict import WeightsFormatError, read_header

TENSOR = "conditioning"
WIDTHS = {3584: "qwen_image"}  # the width of a family's prompt tokens

for _width, _arch in WIDTHS.items():
    g.model_rule("embedding", arch=_arch, tensors=[{"name": TENSOR, "shape": [1, None, _width]}], description="Stored conditioning (one encoded prompt)")


@g.node(
    id="LoadConditioning",
    version="1.0",
    title="Load conditioning",
    category="conditioning",
    keywords=["embedding", "prompt embedding", "stored prompt", "conditioning file", "marigold", "text embeds"],
    description="Load an encoded prompt from a safetensors file that holds one tensor named `conditioning` (1 x tokens x width), such as the "
                "Marigold v2 prompts for Qwen-Image-Edit 2509. The width says which model family it is for.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[In("file", "ModelFile<embedding>", widget=g.w.model("embedding", tuple(WIDTHS.values())))],
    outputs=[Out("conditioning", "Conditioning<A>")],
    device="cpu",
)
def load_conditioning(ctx: g.Context, *, file: g.ModelFileRef) -> dict:
    from safetensors import safe_open

    path = ctx.resolve_model(file)
    name = file.name or path.name
    if path.suffix.lower() != ".safetensors":
        raise g.UserError(f"{name}: a stored conditioning is read from a safetensors file only")
    try:
        header, _ = read_header(path)
        if TENSOR not in header:
            raise g.Unsupported(f"{name}: no tensor named {TENSOR} in it (a textual inversion embedding is used by its name in a prompt)")
        shape = tuple(int(n) for n in header[TENSOR].shape)
        if len(shape) != 3 or shape[0] != 1 or not shape[1]:
            raise g.Unsupported(f"{name}: its conditioning has the shape {list(shape)}, not [1, tokens, width]")
        if shape[2] not in WIDTHS:
            raise g.Unsupported(f"{name}: its tokens are {shape[2]} wide; known are {', '.join(f'{w} ({a})' for w, a in WIDTHS.items())}")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            tensor = f.get_tensor(TENSOR)
    except (WeightsFormatError, OSError) as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    if not tensor.is_floating_point() or not bool(torch.isfinite(tensor).all()):
        raise g.ModelLoadError(f"{name}: its conditioning is not made of finite numbers")
    ctx.log.info("conditioning %s: %d tokens for %s", name, shape[1], WIDTHS[shape[2]])
    return {"conditioning": g.ConditioningValue(arch=WIDTHS[shape[2]], entries=[g.CondEntry(cross_attn=tensor.float())])}
