"""Harness file of Kandinsky ImageSR for `python -m graft_core_dev.check_family kandinsky_sr`.

Tiny random bundle folders in the published layout (model_index.json, transformer/config.json and the safetensors file with
the baked tables): a 2.0-style transformer (equal blocks, separate q/k/v) and a Flash-style one (47 blocks of their own widths,
packed q/k/v, the bridge), and a tiny FLUX.1 autoencoder, handed to the node as the handle Load VAE makes. The chains upscale a picture x4 with 2.0 (one 1024 px
tile), at two creativity levels, and x2 and x1 with Flash (one shared latent, padded to 496 px). Both models are folders:
the chains prove their files, so there is nothing to dry-load.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

NAME = "kandinsky_sr"
PLUGIN = "python/plugins/graft-restore"
EXAMPLES = ["python/plugins/graft-restore/examples/kandinsky-imagesr-upscale-2.0.graft"]
MODEL_FOLDER = "diffusion_models"
DRY: tuple[str, ...] = ()
H, W = 24, 32
SHAPES = {"base": {"up.image": (1, 4 * H, 4 * W, 3)}, "base_creative": {"up.image": (1, 4 * H, 4 * W, 3)},
          "flash": {"up.image": (1, 2 * H, 2 * W, 3)}, "flash_x1": {"up.image": (1, H, W, 3)}}
DIFFERENT = [("base", "up.image", "base_creative", "up.image"), ("flash", "up.image", "flash_x1", "up.image")]
SPARSE: dict = {}
AXES = (4, 6, 6)


def _config(flash: bool):
    from graft_restore.kandinsky_sr import config as C

    blocks = C.FLASH_BLOCKS if flash else 4
    heads = [1 + i % 2 for i in range(blocks)] if flash else [2] * blocks
    ff = [24 + 8 * (i % 3) for i in range(blocks)] if flash else [64] * blocks
    return C.SRConfig(dim=32, time_dim=16, heads=heads, ff=ff, axes_dims=AXES, flash=flash)


def _bundle(folder: Path, flash: bool, seed: int) -> Path:
    import torch

    from graft_core_dev.tiny import writers
    from graft_restore.kandinsky_sr.network import KandinskySR

    cfg = _config(flash)
    gen = torch.Generator().manual_seed(seed)
    state = {}
    for k, v in KandinskySR(cfg, torch.float32).state_dict().items():
        r = torch.randn(v.shape, generator=gen) * (0.3 if "table" in k else 0.1)
        state[k] = 1 + 0.1 * r if k.endswith("_norm.weight") else r
    (folder / "transformer").mkdir(parents=True, exist_ok=True)
    (folder / "model_index.json").write_text(json.dumps({"_class_name": "KandinskyImageSRPipeline", "upscale_factors": [1, 2, 4],
                                                         "one_step_t_by_factor": {"2": 0.15, "4": 0.244, "1": 0.05}}), encoding="utf-8")
    tcfg = {"_class_name": "KandinskyImageSRBakedTransformer3DModel", "axes_dims": list(AXES), "baked_timesteps": list(cfg.timesteps),
            "num_visual_blocks": cfg.blocks, "model_dim": cfg.dim, "time_dim": cfg.time_dim, "baked_visual_modulation": True}
    if flash:
        tcfg["flash_layout"] = [[h, f] for h, f in zip(cfg.heads, cfg.ff)]
    (folder / "transformer" / "config.json").write_text(json.dumps(tcfg), encoding="utf-8")
    writers.write_safetensors(folder / "transformer" / "diffusion_pytorch_model.safetensors", state, dtype=torch.bfloat16)
    return folder


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.families.zimage import ae_shapes
    from graft_core_dev.tiny import writers

    root.mkdir(parents=True, exist_ok=True)
    return {"base": _bundle(root / "tiny-kandinsky-imagesr-2.0", False, seed),
            "flash": _bundle(root / "tiny-kandinsky-imagesr-2.0-flash", True, seed + 1),
            "vae": writers.write_safetensors(root / "tiny-flux-ae.safetensors", writers.seeded(ae_shapes(), seed + 2, scale=0.05),
                                             dtype=torch.float32)}


def _vae(path: Path):
    """The FLUX.1 VAE handle Load VAE (graft.core, not loaded by this pack's harness host) makes for the tiny file."""
    import graft as g
    from graft_worker import _protocol as p

    import graft_core.sdxl.loaders  # noqa: F401  (registers the KL VAE's loader, as graft.core does in the app's worker)
    from graft_core.components.vae import registry
    from graft_core.family import descriptor as d
    from graft_core.toolkit.weights import read_header

    tensors, _ = read_header(path)
    shapes = {k: tuple(t.shape) for k, t in tensors.items()}
    entry, found = registry.detect(shapes)
    found = dict(found)
    arch = found.pop("arch")
    found.pop("label", None)
    ref = g.ModelFileRef(path=path, sha256=None, name=path.name, kind="vae", arch=arch)
    desc = d.component(entry.load, "VAE", ref=ref, path=path, identity=d.file_identity(ref, path), dtype="fp32", arch=arch,
                       nbytes=sum(4 * math.prod(s) for s in shapes.values()), standalone=True, options=found)
    return p.ValueDesc(ty=f"Vae<{arch}>", repr=p.ValueReprInline(value=d.handle(desc)))


def _picture():
    import graft as g
    import torch
    from graft_worker import _protocol as p

    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    img = torch.stack([xx, yy, (xx * yy) ** 0.5], dim=-1)[None]
    return p.ValueDesc(ty="Image", repr=p.ValueReprInline(value=g.ImageValue(img.clamp(0, 1))))


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    picture, vae = _picture(), _vae(files["vae"])

    def load(role: str, id_: str = "sr") -> dict:
        folder = files[role]
        return {"id": id_, "node": "LoadKandinskyImageSR", "inputs": {
            "folder": {"path": str(folder), "name": folder.name, "kind": "diffusion_model", "arch": "kandinsky_imagesr", "folder": True},
            "dtype": "fp32"}}

    def run(role: str, scale: str, creativity: int = 4) -> list[dict]:
        return [load(role), {"id": "up", "node": "KandinskyImageSRUpscale", "inputs": {
            "model": {"$from": "sr.model"}, "vae": vae, "image": picture, "scale": scale, "creativity": creativity}}]

    loads = [load("base"), load("flash", "sr_flash")]  # first: run once in a worker process (no inline values)
    return {"loaders": loads, "base": run("base", "x4"), "base_creative": run("base", "x4", 8), "flash": run("flash", "x2"), "flash_x1": run("flash", "x1", 2)}
