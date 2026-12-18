"""Merge Checkpoints and Bake LoRA: write a new checkpoint file into the run's output folder.

The result goes to `<outputs>/merges/<name>_NNNNN.safetensors`, or into the folder set on the node. Add that folder as a
model folder in the settings to pick the result in a loader.
"""

from __future__ import annotations

from pathlib import Path

import graft as g
from graft import In, Out

from graft_core.image.save import next_path, safe_prefix
from graft_utils.merge import ops

STORES = ["keep", "fp16", "bf16", "fp32", "fp8"]
STORE_HELP = ("How floats are stored: keep = as in checkpoint A, fp16 / bf16 / fp32, or fp8 (large linear weights as scaled fp8 "
              "with seeded stochastic rounding, the rest in 16 bit).")


# The folder input every save node has (graft_core.image.save.SAVE_FOLDER), with the place these nodes save to by default.
FOLDER = In("folder", "String", default="", widget=g.w.folder(),
            description="Where to save. Empty: `merges` in the outputs folder (the project's, else the one in Preferences). A relative "
                        "folder is inside the outputs folder, and a missing one is made.")


def _target(ctx: g.Context, filename: str, chosen: str) -> Path:
    sink = ctx.sink()
    if sink is None:
        raise g.UserError("this node is an output node; the host gave it no output folder")
    sub, stem = safe_prefix(filename, "merged")
    # The engine resolves a folder set on the node into output_dir.
    folder = Path(sink["output_dir"]) if str(chosen or "").strip() else Path(sink["output_dir"]) / "merges"
    if sub:
        folder = folder / sub
    path = next_path(folder, stem, "safetensors")
    return path


def _finish(ctx: g.Context, path: Path, plan: ops.Plan, value, info: dict, seed: int, report: list[str]) -> dict:
    try:
        size = ops.write_plan(path, plan, value, ops.meta(info), seed=seed, check=ctx.check_cancelled)
    except BaseException:
        path.unlink(missing_ok=True)
        path.with_name(path.name + ".partial").unlink(missing_ok=True)
        raise
    report.append(f"saved {path.name} ({size / 2**30:.2f} GiB, {len(plan.specs)} tensors)")
    for line in report:
        ctx.log.info(line)
    return {"file": ctx.emit_file(path, "application/octet-stream", meta={"bytes": size, "name": path.name}), "report": "\n".join(report)}


@g.node(
    id="MergeCheckpoints", version="1.0", title="Merge checkpoints", category="models/merge",
    keywords=["merge", "model merge", "ModelMergeSimple", "add difference", "ModelMergeAdd", "checkpoint save", "CheckpointSave"],
    description="Merge two checkpoints of the same family into a new safetensors file in the output folder. weighted: A * (1 - ratio) + B * ratio. "
                "add_difference: A + (B - C) * ratio, where C is the base B was trained from. Tensors are streamed one at a time, so large "
                "checkpoints need little memory. Checkpoints of other families (different keys or shapes) are refused; quantised and "
                "pickled files are not merged.",
    inputs=[
        In("model_a", "ModelFile<checkpoint>", label="Checkpoint A", widget=g.w.model("checkpoint")),
        In("model_b", "ModelFile<checkpoint>", label="Checkpoint B", widget=g.w.model("checkpoint")),
        In("model_c", "ModelFile<checkpoint>", label="Base C", optional=True, widget=g.w.model("checkpoint"),
           description="add_difference only: the base model B was fine-tuned from."),
        In("mode", "String", default="weighted", choices=["weighted", "add_difference"]),
        In("ratio", "Float", default=0.5, min=0.0, max=2.0, step=0.01, widget=g.w.slider(),
           description="weighted: share of B (0 to 1). add_difference: multiplier of B - C (0 to 2)."),
        In("filename", "String", default="merge", description="Name of the saved file (`_NNNNN` is added); may name a sub-folder."),
        FOLDER,
        In("store", "String", default="keep", choices=STORES, description=STORE_HELP),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed(), advanced=True, description="Seeds fp8 stochastic rounding."),
    ],
    outputs=[Out("file", "File<application/octet-stream>"), Out("report", "String")],
    device="cpu", cache="none", output_node=True,
)
def merge_checkpoints(ctx: g.Context, *, model_a, model_b, model_c, mode, ratio, filename, folder="", store, seed) -> dict:
    if mode == "weighted" and not 0.0 <= ratio <= 1.0:
        raise g.UserError("ratio of a weighted merge is between 0 and 1")
    if mode == "add_difference" and model_c is None:
        raise g.UserError("add_difference needs Base C (the model B was fine-tuned from)")
    try:
        a, b = ops.Source(ctx.resolve_model(model_a)), ops.Source(ctx.resolve_model(model_b))
        c = ops.Source(ctx.resolve_model(model_c)) if mode == "add_difference" else None
        missing_b = set(ops.check_same_family(a, b, "Checkpoint B"))
        missing_c = set(ops.check_same_family(a, c, "Base C")) if c is not None else set()
    except ops.MergeError as err:
        raise g.UserError(str(err)) from err
    report = [f"{mode} merge of {a.path.name} and {b.path.name}" + (f" over {c.path.name}" if c else "") + f" at ratio {ratio:g}"]
    if missing_b or missing_c:
        report.append(f"{len(missing_b | missing_c)} tensors missing in B or C were kept from A")
    plan = ops.plan_output(a.table, store)
    value = ops.merge_value(a, b, c, mode, float(ratio), missing_b, missing_c)
    info = {"mode": mode, "ratio": ratio, "store": store, "a": a.path.name, "b": b.path.name, **({"c": c.path.name} if c else {})}
    try:
        return _finish(ctx, _target(ctx, filename, folder), plan, value, info, int(seed), report)
    except ops.MergeError as err:
        raise g.UserError(str(err)) from err


@g.node(
    id="BakeLoRA", version="1.0", title="Bake LoRAs into checkpoint", category="models/merge",
    keywords=["bake", "merge lora", "lora into checkpoint", "LoraSave", "checkpoint save"],
    description="Add up to three LoRAs permanently to a checkpoint and save the result in the output folder (LoRA, LoCon, LoHa, LoKr, full diff "
                "and DoRA). The LoRA must use the checkpoint's own module names (kohya names of the LDM layout, or the file's native layout); "
                "adapters that do not apply stop the bake unless skip_unmapped is set. Other layouts go through Load LoRA. Baking runs in float32 "
                "and the result is stored as chosen.",
    inputs=[
        In("model", "ModelFile<checkpoint>", label="Checkpoint", widget=g.w.model("checkpoint")),
        In("lora_1", "ModelFile<lora>", label="LoRA 1", widget=g.w.model("lora")),
        In("strength_1", "Float", default=1.0, min=-4.0, max=4.0, step=0.05, widget=g.w.slider()),
        In("lora_2", "ModelFile<lora>", label="LoRA 2", optional=True, widget=g.w.model("lora")),
        In("strength_2", "Float", default=1.0, min=-4.0, max=4.0, step=0.05, widget=g.w.slider()),
        In("lora_3", "ModelFile<lora>", label="LoRA 3", optional=True, widget=g.w.model("lora")),
        In("strength_3", "Float", default=1.0, min=-4.0, max=4.0, step=0.05, widget=g.w.slider()),
        In("filename", "String", default="baked", description="Name of the saved file (`_NNNNN` is added); may name a sub-folder."),
        FOLDER,
        In("store", "String", default="keep", choices=STORES, description=STORE_HELP),
        In("skip_unmapped", "Bool", default=False, advanced=True, description="Bake the adapters that map and skip the rest (reported)."),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed(), advanced=True, description="Seeds fp8 stochastic rounding."),
    ],
    outputs=[Out("file", "File<application/octet-stream>"), Out("report", "String")],
    device="cpu", cache="none", output_node=True,
)
def bake_lora(ctx: g.Context, *, model, lora_1, strength_1, lora_2, lora_3, strength_2, strength_3, filename, folder="", store, skip_unmapped, seed) -> dict:
    loras = [(ctx.resolve_model(r), float(s)) for r, s in ((lora_1, strength_1), (lora_2, strength_2), (lora_3, strength_3)) if r is not None]
    try:
        a = ops.Source(ctx.resolve_model(model))
        jobs, report = ops.plan_bake(a.table, loras, bool(skip_unmapped))
    except ops.MergeError as err:
        raise g.UserError(str(err)) from err
    plan = ops.plan_output(a.table, store)
    info = {"store": store, "base": a.path.name, "loras": [[p.name, s] for p, s in loras]}
    try:
        return _finish(ctx, _target(ctx, filename, folder), plan, ops.bake_value(a, jobs), info, int(seed), report)
    except ops.MergeError as err:
        raise g.UserError(str(err)) from err
