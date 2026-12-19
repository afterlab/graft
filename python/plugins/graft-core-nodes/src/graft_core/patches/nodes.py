"""ApplyModelPatch: attach a `model_patch` file to a model's patch points for its sampler runs (patches.model_patch)."""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_core.patches import control, fun_union, lllite, model_patch  # noqa: F401 (fun_union, lllite register their kinds)
from graft_core.sdxl.descriptors import file_identity


@g.node(
    id="ApplyModelPatch",
    version="1.0",
    title="Apply Model Patch",
    category="loaders/patches",
    keywords=["model patch", "ModelPatchLoader", "controlnet union", "patch"],
    description="Attach a model patch file (from the model_patches folder: control-union patches, VACE, LLLite and other "
                "patch networks a plugin supports) to the model's patch points. The patch runs inside the network during "
                "sampling and is detached afterwards; chain several to stack them. The file's kind is detected unless "
                "given.",
    type_params={"A": g.arch()},
    inputs=[
        In("model", "Model<A>"),
        In("patch", "ModelFile<model_patch>", label="Model patch", widget=g.w.model("model_patch")),
        In("strength", "Float", default=1.0, min=-4.0, max=4.0, step=0.05, widget=g.w.slider(), description="A factor on what the patch adds (1 = as trained, 0 = nothing)."),
        In("kind", "String", default="auto", advanced=True, description="auto detects the patch kind from the file."),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    models=["model"],
)
def apply_model_patch(ctx: g.Context, *, model: g.ModelHandle, patch: g.ModelFileRef, strength: float, kind: str = "auto") -> dict:
    path = ctx.resolve_model(patch)
    name = patch.name or path.name
    try:
        keys, meta = model_patch.read_header(path)
    except (OSError, ValueError) as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    if kind in ("", "auto"):
        found = model_patch.detect_kind(keys, meta)
        if found is None:
            known = ", ".join(model_patch.kinds()) or "none loaded"
            raise g.Unsupported(f"{name}: not a model patch kind a loaded plugin handles (kinds: {known})")
        kind = found
    elif kind not in model_patch.kinds():
        raise g.UserError(f"{name}: unknown model patch kind {kind!r}")
    if kind in control.CONTROL_KINDS:
        raise g.UserError(f"{name}: a {control.CONTROL_KINDS[kind].title} patch needs a control image; use Apply control patch "
                          "on the conditioning instead")
    if strength == 0.0:
        return {"model": model}
    file = {"sha256": file_identity(patch, path), "path": str(path), "name": name}
    descriptor = model_patch.with_patch(dict(model.descriptor), file, kind, strength)
    ctx.log.info("model patch %s (%s) at strength %g on %s", name, kind, strength, model.arch)
    return {"model": g.ModelHandle(descriptor=descriptor, key=model.key, arch=model.arch)}


def _conditioning(value: g.ConditioningValue | None, side: str) -> g.ConditioningValue | None:
    if value is not None and not value.entries:
        raise g.UserError(f"the {side} conditioning has no entries")
    return value


@g.node(
    id="ApplyControlPatch",
    version="1.0",
    title="Apply control patch",
    category="conditioning/controlnet",
    keywords=["ZImageFunControlnet", "QwenImageDiffsynthControlnet", "ModelPatchLoader", "Fun ControlNet Union", "controlnet union",
              "ControlNet-LLLite", "LLLite", "control patch", "controlnet", "FLUX.2 Fun ControlNet", "MiniMax H3 Fun ControlNet",
              "control video"],
    description="Guide sampling with a control patch and a control map (canny, depth, pose, line art, ... from a preprocessor): "
                "Fun ControlNet Union for Z-Image, Qwen-Image, Qwen-Image 2.1 and FLUX.2 dev (the map is encoded with the "
                "model's VAE), Fun ControlNet Union for MiniMax H3 with a control video (the frames of the image batch, "
                "encoded with the H3 video VAE; text to video only), or an Anima ControlNet-LLLite. The patch runs inside the "
                "network while sampling and is removed afterwards; chain the node to stack controls. The same conditioning "
                "works in hires passes and tiled upscales.",
    type_params={"A": g.arch()},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>", optional=True,
           description="Receives the same control, as the reference pipelines do; leave unwired to control the positive side only."),
        In("patch", "ModelFile<model_patch>", label="Control patch", widget=g.w.model("model_patch")),
        In("image", "Image", description="The control map in frame space. For MiniMax H3 the batch is the control video, one "
                                         "frame per picture (fitted to the clip's length: the last frame repeats, extra "
                                         "frames are dropped)."),
        In("strength", "Float", default=1.0, min=0.0, max=2.0, step=0.01, widget=g.w.slider(),
           description="Scale of the control (the releases suggest 0.65 to 1.0; FLUX.2 dev 0.65 to 0.8)."),
        In("start_percent", "Float", default=0.0, min=0.0, max=1.0, step=0.01,
           description="The control starts at this share of the schedule (in model time). Qwen-Image 2.1 with the loader's "
                       "kv_cache on needs the whole schedule (0 to 1)."),
        In("end_percent", "Float", default=1.0, min=0.0, max=1.0, step=0.01),
        In("vae", "Vae<A>", label="VAE", optional=True,
           description="The model's VAE: Fun ControlNet Union reads the map as a latent at the sampling size; LLLite does not use it."),
        In("resize", "String", default="crop", choices=list(control.RESIZE_MODES), advanced=True,
           description="How the map meets a latent of another aspect: crop to cover, fit with black bars, or stretch."),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>")],
    device="cpu",
    models=["patch"],
)
def apply_control_patch(ctx: g.Context, *, positive, negative, patch: g.ModelFileRef, image, strength: float, start_percent: float,
                        end_percent: float, vae=None, resize: str = "crop") -> dict:
    from graft_core.image.tensors import rgb_of

    positive, negative = _conditioning(positive, "positive"), _conditioning(negative, "negative")
    path = ctx.resolve_model(patch)
    name = patch.name or path.name
    try:
        keys, meta = model_patch.read_header(path)
    except (OSError, ValueError) as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    hits = [k for k in control.CONTROL_KINDS.values() if k.detect(keys, meta)]
    if len(hits) != 1:
        known = ", ".join(k.title for k in control.CONTROL_KINDS.values())
        raise g.Unsupported(f"{name}: not a control patch Graft reads ({known})")
    kind = hits[0]
    if positive.arch not in kind.archs:
        raise g.UserError(f"{name}: a {kind.title} patch guides {', '.join(kind.archs)} models, not {positive.arch}")
    if kind.check is not None:
        kind.check(keys, meta)
    if not 0.0 <= start_percent <= end_percent <= 1.0:
        raise g.UserError(f"need 0 <= start_percent <= end_percent <= 1, got {start_percent} and {end_percent}")
    if resize not in control.RESIZE_MODES:
        raise g.UserError(f"resize must be one of {list(control.RESIZE_MODES)}, got {resize!r}")
    if kind.hint == "latent" and vae is None:
        raise g.UserError(f"vae: a {kind.title} patch encodes its map with the VAE; wire the model's VAE")
    if strength == 0.0:
        return {"positive": positive, "negative": negative}
    hint = rgb_of(image).detach().to("cpu", torch.float32)
    record = {"file": {"sha256": file_identity(patch, path), "path": str(path), "name": name}, "kind": kind.name,
              "strength": float(strength), "start_percent": float(start_percent), "end_percent": float(end_percent), "resize": resize,
              "vae": vae.descriptor if kind.hint == "latent" else None}
    ctx.log.info("control patch %s (%s): strength %g, window %g-%g, map %dx%d", name, kind.title, strength, start_percent, end_percent,
                 hint.shape[2], hint.shape[1])

    def apply(cond: g.ConditioningValue) -> g.ConditioningValue:
        return g.ConditioningValue(arch=cond.arch, entries=[control.with_control(e, record, hint) for e in cond.entries])

    return {"positive": apply(positive), "negative": None if negative is None else apply(negative)}
