"""Harness file of Hunyuan3D 2.1 shape for `python -m graft_core_dev.check_family hunyuan3d`.

One tiny random checkpoint in the single-file layout (`model.*` DiT with skip and MoE blocks, `vae.*` ShapeVAE, `conditioner.main_image_encoder.model.*`
DINOv2 under transformers 4.x names, fp16) and the same tensors as the release's pickled `.ckpt` (three nested state dicts).
The `full` chains run image -> conditioning -> shape latent -> mesh -> render in-process; `ckpt` repeats `full` from the
pickle and must give the same latent and mesh. `dry` dry-loads the captured header of the single-file release
(`$GRAFT_SCRATCH_DIR/headers/hunyuan3d/`).
"""

from __future__ import annotations

from pathlib import Path

NAME = "hunyuan3d"
PLUGIN = "python/plugins/graft-3d"
EXAMPLES = ["python/plugins/graft-3d/examples/hunyuan3d-shape.graft"]
MODEL_FOLDER = "mesh_models"
DRY = ("model",)
SIZE = 64
SHAPES = {name: {"render.image": (2, SIZE, SIZE, 3), "render.mask": (2, SIZE, SIZE)} for name in ("full", "full_seed2", "ckpt")}
DIFFERENT = [("full", "latent.latent", "full_seed2", "latent.latent")]
EQUAL = [("full", "cond.conditioning", "full_seed2", "cond.conditioning"), ("full", "latent.latent", "ckpt", "latent.latent"),
         ("full", "mesh.mesh", "ckpt", "mesh.mesh")]

_OLD_DINO = (("attention.q_proj.", "attention.attention.query."), ("attention.k_proj.", "attention.attention.key."),
             ("attention.v_proj.", "attention.attention.value."), ("attention.o_proj.", "attention.output.dense."))


def _networks(seed: int):
    import torch

    from graft_3d.hunyuan3d.config import DiTConfig, VAEConfig
    from graft_3d.hunyuan3d.dit import ShapeDiT
    from graft_3d.hunyuan3d.loaders import dino_network
    from graft_3d.hunyuan3d.vae import ShapeVAE

    torch.manual_seed(seed)
    dit = ShapeDiT(DiTConfig(in_channels=8, hidden=64, depth=5, heads=2, context=32, mlp_hidden=128, time_hidden=256, moe_layers=[3, 4],
                             skip_layers=[3, 4], num_experts=4, expert_hidden=64))
    vae = ShapeVAE(VAEConfig(embed_dim=8, width=32, heads=2, decoder_layers=2, encoder_layers=1, num_freqs=8, point_feats=4, mlp_hidden=64))
    dino = dino_network({"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64, "patch_size": 14,
                         "image_size": 56, "layer_norm_eps": 1e-6, "layerscale_value": 1.0, "use_swiglu_ffn": False, "qkv_bias": True})
    with torch.no_grad():
        for block in dit.blocks:
            if hasattr(block, "moe"):
                block.moe.gate.weight.normal_(0, 0.5)
        for p in (*dit.parameters(), *vae.parameters()):
            if p.ndim == 1 and p.shape[0] > 1:
                p.add_(torch.randn_like(p) * 0.05)  # norm gains and biases off their initial values
        vae.geo_decoder.output_proj.weight.mul_(20)  # a field with surfaces inside the volume
    return dit, vae, dino


def _state(seed: int) -> dict:
    dit, vae, dino = _networks(seed)
    sd = {f"model.{k}": v for k, v in dit.state_dict().items()}
    sd |= {f"vae.{k}": v for k, v in vae.state_dict().items()}
    for k, v in dino.state_dict().items():
        for new, old in _OLD_DINO:
            k = k.replace(new, old)
        sd[f"conditioner.main_image_encoder.model.{k}"] = v
    return {k: v.detach().contiguous() for k, v in sd.items()}


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.tiny import writers

    root.mkdir(parents=True, exist_ok=True)
    state = _state(seed)
    single = writers.write_safetensors(root / "hunyuan3d-2.1-tiny.safetensors", state, dtype=torch.float16)
    nested: dict[str, dict] = {"model": {}, "vae": {}, "conditioner": {}}
    for k, v in state.items():
        top, rest = k.split(".", 1)
        nested[top][rest] = v.to(torch.float16) if v.is_floating_point() else v
    pickle = root / "hunyuan3d-2.1-tiny.ckpt"
    torch.save(nested, pickle)
    return {"model": single, "ckpt": pickle}


def _image():
    import graft as g
    import torch
    from graft_worker import _protocol as p

    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 96), torch.linspace(-1, 1, 80), indexing="ij")
    disc = ((xx * 1.2) ** 2 + yy**2 < 0.5).float()
    rgb = torch.stack([0.8 * disc + 0.1, 0.3 + 0.4 * (xx + 1) / 2, 0.6 - 0.3 * disc], dim=-1)[None]
    return (p.ValueDesc(ty="Image", repr=p.ValueReprInline(value=g.ImageValue(rgb.clamp(0, 1)))),
            p.ValueDesc(ty="Mask", repr=p.ValueReprInline(value=g.MaskValue(disc[None]))))


def _file(path: Path) -> dict:
    return {"path": str(path), "name": path.name, "kind": "mesh_model", "arch": "hunyuan3d"}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(role: str) -> dict:
        return {"id": "load", "node": "LoadHunyuan3D", "inputs": {"file": _file(files[role]), "dtype": "auto"}}

    def full(seed: int, role: str = "model") -> list[dict]:
        image, mask = _image()
        return [load(role),
                {"id": "cond", "node": "Hunyuan3DEncodeImage", "inputs": {"encoder": {"$from": "load.encoder"}, "image": image, "mask": mask}},
                {"id": "latent", "node": "Hunyuan3DShapeLatent", "inputs": {"model": {"$from": "load.model"}, "conditioning": {"$from": "cond.conditioning"},
                                                                         "seed": seed, "steps": 3, "guidance": 5.0}},
                {"id": "mesh", "node": "Hunyuan3DDecodeShape", "inputs": {"vae": {"$from": "load.vae"}, "latent": {"$from": "latent.latent"},
                                                                          "resolution": 16, "chunk": 2048}},
                {"id": "render", "node": "RenderMesh", "inputs": {"mesh": {"$from": "mesh.mesh"}, "frames": 2, "width": SIZE, "height": SIZE}}]

    return {"loaders": [load("model")], "full": full(11), "full_seed2": full(12), "ckpt": full(11, "ckpt")}


def dry(header: dict):
    """The three networks (on meta) sized from the header, under the file's prefixes."""
    import torch.nn as nn

    from graft_core_dev.tiny.dry import DryReport, dry_load

    from graft_3d.hunyuan3d import config, loaders

    shapes = {k: getattr(v, "shape", v) for k, v in header.items()}
    if not loaders.is_hunyuan3d(shapes):
        return DryReport(error="not a Hunyuan3D 2.1 shape checkpoint")
    parts = loaders.split(shapes)

    def build(_s):
        root = nn.Module()
        root.model = loaders.dit_network(config.dit_config(parts["dit"]).to_json())
        root.vae = loaders.vae_network(config.vae_config(parts["vae"]).to_json())
        cond, enc = nn.Module(), nn.Module()
        enc.model = loaders.dino_network(config.dino_config(parts["dino"]))
        cond.main_image_encoder = enc
        root.conditioner = cond
        return root

    def convert(s):
        import torch

        with torch.device("meta"):
            want = set(loaders.dino_network(config.dino_config(parts["dino"])).state_dict())
        dino = loaders.dino_rename({k[len(config.DINO_PREFIX):]: v for k, v in s.items() if k.startswith(config.DINO_PREFIX)}, want)
        return {**{k: v for k, v in s.items() if not k.startswith(config.DINO_PREFIX)}, **{config.DINO_PREFIX + k: v for k, v in dino.items()}}

    return dry_load(header, build, convert)
