"""Harness file of Apple FLiTo for `python -m graft_core_dev.check_family flito`.

A tiny random FLiTo folder laid out as the diffusers release (`flito_1step_diffusers/`: a part folder each with its config.json and
weights, DINOv2 with registers saved the way transformers names its keys, the modular pipeline's index at the top) at small widths: 64
latent tokens of 8 channels, a 16^3 voxel query grid decoded to the 64^3 occupancy grid, two Gaussians a cell. The occupancy decoder's
last bias is set so that about a hundred cells are occupied. `full` runs picture and mask -> FLiTo -> splat -> two orbit frames and the
mesh (FlexiCubes, coloured from the Gaussians) -> two frames; `seed2` the same with another seed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

NAME = "flito"
PLUGIN = "python/plugins/graft-3d"
EXAMPLES = ["python/plugins/graft-3d/examples/flito-cut-out-png.graft"]
MODEL_FOLDER = "mesh_models"
SIZE = 48
SHAPES = {name: {"turn.image": (2, SIZE, SIZE, 3), "turn.mask": (2, SIZE, SIZE), "view.image": (2, SIZE, SIZE, 3)} for name in ("full", "seed2")}
DIFFERENT = [("full", "splat.splat", "seed2", "splat.splat"), ("full", "mesh.mesh", "seed2", "mesh.mesh")]
# The bias of the occupancy decoder's last convolution: on these random weights it leaves about a hundred of the 64^3 cells occupied.
OCCUPANCY_BIAS = -2.0

DINO = {"architectures": ["Dinov2WithRegistersModel"], "model_type": "dinov2_with_registers", "hidden_size": 32, "num_hidden_layers": 4,
        "num_attention_heads": 2, "num_register_tokens": 4, "patch_size": 14, "image_size": 518, "mlp_ratio": 4, "layerscale_value": 1.0,
        "layer_norm_eps": 1e-6, "qkv_bias": True, "use_swiglu_ffn": False, "hidden_act": "gelu", "num_channels": 3}
_VOXEL = {"latent_channels": 8, "hidden_dim": 32, "inner_dim": 64, "num_layers": 1, "num_attention_heads": 2, "num_self_attention": 1,
          "mlp_ratio": 2, "resolution": 16, "out_channels": 8}
TINY = {
    "image_adapter": {"patch_size": 14, "in_channels": 4, "embed_dim": 32, "num_prefix_tokens": 5, "dino_layers": [0, 1, 2, 3]},
    "transformer": {"num_latents": 64, "latent_channels": 8, "cond_channels": 160, "hidden_dim": 64, "num_layers": 2, "num_attention_heads": 2,
                    "ffn_inner_dim": 128, "num_time_tokens": 4, "frequency_dim": 32},
    "voxel_decoder": _VOXEL,
    "occupancy_decoder": {"latent_channels": 8, "out_channels": 1, "block_out_channels": [32, 16, 8], "layers_per_block": 1, "num_mid_blocks": 1},
    "gaussian_decoder": {"latent_channels": 8, "hidden_dim": 32, "num_layers": 1, "num_attention_heads": 2, "num_self_attention": 2, "mlp_ratio": 2,
                         "num_pos_freqs": 4, "max_pos_freq_log2": 12.0, "gaussians_per_voxel": 2, "sh_degree": 3, "window_size": 0.25,
                         "offset_scale": 0.05, "scale_max": 0.01, "scale_min": 0.001, "opacity_bias": 0.1},
    "mesh_voxel_decoder": _VOXEL,
    "mesh_decoder": {"latent_channels": 8, "hidden_dim": 32, "num_layers": 1, "num_attention_heads": 2, "num_self_attention": 2, "mlp_ratio": 2,
                     "num_pos_freqs": 4, "max_pos_freq_log2": 12.0, "window_size": 0.25, "upsample_channels": [32, 32], "out_channels": 101},
}


def _randomise(module, seed: int) -> None:
    import torch

    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            leaf = name.rsplit(".", 1)[-1]
            if leaf.endswith("_scale"):
                p.copy_(0.5 + 0.1 * torch.randn(p.shape, generator=gen))
            elif p.ndim == 1 and leaf == "weight":
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=gen))
            elif p.ndim == 1:
                p.copy_(0.05 * torch.randn(p.shape, generator=gen))
            else:
                p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(p[0].numel()))


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch
    from safetensors.torch import save_file

    from graft_3d.flito import loaders

    net = loaders.FLiTo({part: dict(DINO) if part == "image_encoder" else dict(cfg) for part, cfg in {"image_encoder": DINO, **TINY}.items()})
    for i, (part, module) in enumerate(net.named_children()):
        _randomise(module, seed * 10 + i)
    with torch.no_grad():
        net.occupancy_decoder.conv_out.bias.fill_(OCCUPANCY_BIAS)
    folder = root / loaders.FOLDER
    for part, module in net.named_children():
        (folder / part).mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().contiguous() for k, v in module.state_dict().items()}
        name = "model.safetensors" if part == "image_encoder" else "diffusion_pytorch_model.safetensors"
        save_file(state, str(folder / part / name))
        cfg = dict(DINO) if part == "image_encoder" else {"_class_name": loaders.PARTS[part][0], **TINY[part]}
        (folder / part / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (folder / "modular_model_index.json").write_text(json.dumps({"_class_name": "ModularPipeline"}), encoding="utf-8")
    return {"model": folder}


def _picture():
    import graft as g
    import torch
    from graft_worker import _protocol as p

    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 72), torch.linspace(-1, 1, 96), indexing="ij")
    alpha = ((0.5 - ((xx - 0.1) ** 2 / 0.5 + yy**2 / 0.4)) * 8).clamp(0, 1)
    rgb = torch.stack([0.7 * alpha + 0.2, 0.3 + 0.4 * (xx + 1) / 2, 0.6 - 0.3 * alpha], dim=-1)[None]
    return (p.ValueDesc(ty="Image", repr=p.ValueReprInline(value=g.ImageValue(rgb.clamp(0, 1)))),
            p.ValueDesc(ty="Mask", repr=p.ValueReprInline(value=g.MaskValue(alpha[None]))))


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    folder = files["model"]
    load = {"id": "load", "node": "LoadFLiTo", "inputs": {"folder": {"path": str(folder), "name": folder.name, "kind": "mesh_model", "arch": "flito"},
                                                          "dtype": "fp32", "residency": "auto"}}

    def run(seed: int) -> list[dict]:
        image, mask = _picture()
        given = {"model": {"$from": "load.model"}, "image": image, "mask": mask, "seed": seed, "fill_ratio": 0.8, "occupancy_threshold": 0.5}
        return [load,
                {"id": "splat", "node": "ImageToSplatFLiTo", "inputs": given},
                {"id": "turn", "node": "RenderSplat", "inputs": {"splat": {"$from": "splat.splat"}, "frames": 2, "width": SIZE, "height": SIZE}},
                {"id": "mesh", "node": "ImageToMeshFLiTo", "inputs": given},
                {"id": "view", "node": "RenderMesh", "inputs": {"mesh": {"$from": "mesh.mesh"}, "frames": 2, "width": SIZE, "height": SIZE}}]

    return {"loaders": [load], "full": run(42), "seed2": run(7)}
