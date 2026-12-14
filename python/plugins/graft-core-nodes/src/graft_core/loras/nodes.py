"""LoadLoRA (node-catalog.md section 2, engine in 4.5)."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.family.registry import find_family
from graft_core.loras.engine import plan, require_ok, with_patch
from graft_core.sdxl.descriptors import file_identity


@g.node(
    id="LoadLoRA",
    version="1.0",
    title="Load LoRA",
    category="loaders/lora",
    keywords=["LoraLoader", "LoraLoaderModelOnly", "lora loader"],
    description="Patch a model (and its text encoders) with a LoRA: kohya, LyCORIS LoCon (with Tucker), LoHa, LoKr, full diff "
                "and DoRA, on every family with LoRA support (kohya, XLabs, diffusers / ai-toolkit and PEFT layouts). Separate model and clip "
                "strengths; chain several to stack them. Base weights stay loaded: fp16 / bf16 weights are merged with "
                "CPU backups, fp8 / GGUF / NF4 weights get a side path. Every key must map: anything that does not fails "
                "with a report.",
    type_params={"A": g.arch()},
    inputs=[
        In("model", "Model<A>"),
        In("clip", "Clip<A>", label="CLIP", optional=True, description="Leave empty to patch the model only."),
        In("lora", "ModelFile<lora>", label="LoRA", widget=g.w.model("lora")),
        In("strength_model", "Float", default=1.0, min=-4.0, max=4.0, step=0.05, widget=g.w.slider()),
        In("strength_clip", "Float", label="Strength CLIP", default=1.0, min=-4.0, max=4.0, step=0.05, widget=g.w.slider()),
        In("apply", "String", default="auto", choices=["auto", "side_path"], advanced=True,
           description="auto merges into fp16 / bf16 weights and uses a side path on quantised ones; side_path never "
                       "touches the base weights."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>"), Out("clip", "Clip<A>", label="CLIP")],
    device="cpu",
    models=["model", "clip"],
    comfy=g.comfy("LoraLoader", inputs={"lora_name": "lora"}, outputs=["model", "clip"],
                   widgets=["lora", "strength_model", "strength_clip"]),
)
def load_lora(ctx: g.Context, *, model: g.ModelHandle, clip: g.ModelHandle | None, lora: g.ModelFileRef,
              strength_model: float, strength_clip: float, apply: str, residency: str = "auto") -> dict:
    if apply not in ("auto", "side_path"):
        raise g.UserError(f"apply must be auto or side_path, got {apply!r}")
    path = ctx.resolve_model(lora)
    name = lora.name or path.name
    family = find_family(model.arch)
    if family is None or family.lora is None:
        raise g.Unsupported(f"{name}: no LoRA support for {model.arch} models")
    file = {"sha256": file_identity(lora, path), "path": str(path), "name": name}
    reports = {}
    out = {"model": model, "clip": clip}
    for role, handle, strength, target in (("model", model, strength_model, family.lora_component), ("clip", clip, strength_clip, "clip")):
        if handle is None:
            continue
        patch = {"kind": "lora", "file": file, "strength": float(strength), "targets": target,
                 "apply": "side" if apply == "side_path" else "auto"}
        planned, report = plan(handle, patch, clip=role == "clip")
        require_ok(report, name)
        reports[role] = report
        if strength != 0.0 and planned:
            out[role] = with_patch(handle, patch, clip=role == "clip")
    if g.residency_of(residency) != "auto":
        # the patched model and clip follow this node's choice (auto leaves what the loaders set)
        out = {role: None if h is None else g.ModelHandle(descriptor=g.with_residency(h.descriptor, residency), key=h.key, arch=h.arch)
               for role, h in out.items()}
    if not any(r.matched for r in reports.values()):
        raise g.UserError(f"{name}: no adapter of this file applies to the given inputs ({reports['model'].summary()})")
    for role, report in reports.items():
        ctx.log.info("LoRA %s on the %s (strength %g): %s", name, role, strength_model if role == "model" else strength_clip, report.summary())
    if clip is None and reports["model"].skipped:
        ctx.log.info("LoRA %s: %d text encoder adapters not applied (no clip input)", name, sum(reports["model"].skipped.values()))
    return out
