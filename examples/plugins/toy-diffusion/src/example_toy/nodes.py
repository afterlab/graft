"""Nodes of the toy architecture: loader, LoRA, sampler (docs/plugins.md, worked examples 2 and 3)."""

from __future__ import annotations

import time
from pathlib import Path

import graft as g
from graft import In, Out
from graft_core.toolkit import descriptors
from graft_core.toolkit.sampling import unread_settings

from example_toy import files

CATEGORY = "examples/toy"
LOADER = "example_toy.denoiser"  # the model_loader id: dotted, namespaced by the plugin


@g.model_loader(LOADER)
def build(descriptor: dict):
    """Descriptor -> module. The model manager calls this through the entry's `load` and again whenever it has
    to rebuild the module: after a worker restart, for a prefetch, or after dropping it to the mmap tier."""
    return files.load(Path(descriptor["path"]))


@g.node(
    id="LoadToyModel",
    version="1.0",
    title="Load toy denoiser",
    category=CATEGORY,
    description="Load a toy denoiser file: bf16 / fp16 / fp32 or fp8 safetensors, or a GGUF with Q8_0 weights. "
                "The weights keep their storage format; nothing is converted.",
    type_params={"A": g.arch(from_model_file="file")},  # A = the arch the registry detected for the file
    inputs=[
        In("file", "ModelFile<toy_denoiser>", widget=g.w.model("toy_denoiser"), label="Model file"),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
)
def load_toy_model(ctx: g.Context, *, file: g.ModelFileRef, residency: str = "auto") -> dict:
    path = ctx.resolve_model(file)
    info = files.inspect(path)  # header only: cheap, and a wrong file fails here with ModelLoadError
    # The descriptor is plain JSON the worker can rebuild the module from; its key names the weights (file and storage).
    descriptor = g.with_residency(descriptors.component(
        LOADER, "denoiser", ref=file, path=path, identity=descriptors.file_identity(file, path), dtype=info.storage,
        arch=file.arch or "toydiff", nbytes=info.nbytes, storage=info.storage), residency)
    # Register the entry: the manager calls load() now unless the module is resident already (a cached key), and
    # again through the registered loader whenever it has to rebuild it.
    ctx.models.get(descriptor["key"], load=lambda: build(descriptor), bytes_hint=info.nbytes,
                   label=descriptor["name"], arch=descriptor["arch"], residency=residency)
    ctx.log.info("toy denoiser %s: %s, %s weights, hidden %d", descriptor["name"], info.format, info.storage, info.hidden)
    return {"model": descriptors.handle(descriptor)}


@g.node(
    id="LoadToyLoRA",
    version="1.0",
    title="Load toy LoRA",
    category=CATEGORY,
    description="Add a LoRA to a toy denoiser. The base weights are not touched: the returned model carries the "
                "patch in its descriptor and the sampler installs it as a side path for its own call. Chain several "
                "to stack them.",
    type_params={"A": g.arch(bound="toydiff")},
    inputs=[
        In("model", "Model<A>"),
        In("lora", "ModelFile<lora>", widget=g.w.model("lora", arch="toydiff"), label="LoRA"),
        In("strength", "Float", default=1.0, min=-2.0, max=2.0, step=0.05, widget=g.w.slider()),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    models=["model"],
)
def load_toy_lora(ctx: g.Context, *, model: g.ModelHandle, lora: g.ModelFileRef, strength: float) -> dict:
    path = ctx.resolve_model(lora)
    down, up, _ = files.read_lora(path)
    hidden = files.inspect(Path(model.descriptor["path"])).hidden
    if down.shape[1] != hidden or up.shape[0] != 3:
        raise g.UserError(f"{lora.name or path.name}: made for hidden size {down.shape[1]}, the model has {hidden}")
    patch = {"path": str(path), "sha256": descriptors.file_identity(lora, path), "strength": float(strength)}
    descriptor = {**model.descriptor, "loras": [*model.descriptor.get("loras", []), patch]}
    ctx.log.info("toy LoRA %s, rank %d, strength %g", lora.name or path.name, down.shape[0], strength)
    # Same key: the base entry stays shared by every handle derived from it; only the descriptor differs.
    return {"model": g.ModelHandle(descriptor=descriptor, key=model.key, arch=model.arch)}


@g.node(
    id="ToySample",
    version="1.0",
    title="Toy sampler",
    category=CATEGORY,
    description="Grow an image out of seeded noise with the toy denoiser (Euler steps on its x0 estimate). Reports "
                "progress per step, sends a live preview and stops at once when the run is cancelled.",
    type_params={"A": g.arch(bound="toydiff")},
    inputs=[
        In("model", "Model<A>"),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        In("steps", "Int", default=24, min=1, max=200, widget=g.w.slider()),
        In("width", "Int", default=512, min=64, max=2048, step=8),
        In("height", "Int", default=512, min=64, max=2048, step=8),
        In("sigma_max", "Float", default=1.0, min=0.1, max=4.0, step=0.05, advanced=True, label="Sigma max",
           description="Noise size of the first step."),
        In("delay_ms", "Int", default=0, min=0, max=2000, advanced=True, label="Delay per step (ms)",
           description="Slow each step down to watch the preview or try cancel."),
    ],
    outputs=[Out("image", "Image")],
    device="any",
    models=["model"],
)
def toy_sample(ctx: g.Context, *, model: g.ModelHandle, seed: int, steps: int, width: int, height: int,
               sigma_max: float, delay_ms: int) -> dict:
    import torch

    from example_toy.model import loras

    unread_settings(ctx, model)  # this node samples by itself: what a node such as Step cache put on the model is named, not ignored
    patches = []
    for p in model.descriptor.get("loras", []):
        down, up, scale = files.read_lora(Path(p["path"]))
        patches.append((down, up, scale * p["strength"]))
    entry = ctx.models.materialize(model)  # rebuilt through the registered loader if it is not resident
    with ctx.models.use(entry):  # pinned and placed for this call; unpinned again on exit
        module = entry.module
        dev = g.module_device(module)  # where its inputs go: not read from a parameter (a streamed model's blocks wait on the CPU)
        patches = [(d.to(dev), u.to(dev), s) for d, u, s in patches]
        x = 0.5 + sigma_max * ctx.noise(seed, (1, 3, height, width)).to(dev)
        sigmas = torch.linspace(sigma_max, 0.0, steps + 1).tolist()
        step = ctx.step_callback(steps, arch=model.arch)  # progress + throttled preview + cancel check
        ctx.log.info("toy sampler: %d steps at %dx%d on %s, %d LoRA(s)", steps, width, height, dev, len(patches))
        with torch.inference_mode(), loras(module, patches):
            for i in range(steps):
                s, s_next = sigmas[i], sigmas[i + 1]
                x0 = module(x, s).clamp(0.0, 1.0)
                x = x0 + (s_next / s) * (x - x0)  # Euler step of the probability-flow ODE
                if delay_ms:
                    time.sleep(delay_ms / 1000)
                step(i, x0)  # raises graft.Cancelled when the user cancelled: never catch it
    return {"image": g.ImageValue(x.clamp(0.0, 1.0).movedim(1, -1).float().contiguous())}
