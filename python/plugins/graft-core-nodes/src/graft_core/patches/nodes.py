"""ApplyModelPatch: attach a `model_patch` file to a model's patch points for its sampler runs (patches.model_patch)."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.patches import model_patch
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
        In("strength", "Float", default=1.0, min=-4.0, max=4.0, step=0.05, widget=g.w.slider()),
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
    if strength == 0.0:
        return {"model": model}
    file = {"sha256": file_identity(patch, path), "path": str(path), "name": name}
    descriptor = model_patch.with_patch(dict(model.descriptor), file, kind, strength)
    ctx.log.info("model patch %s (%s) at strength %g on %s", name, kind, strength, model.arch)
    return {"model": g.ModelHandle(descriptor=descriptor, key=model.key, arch=model.arch)}
