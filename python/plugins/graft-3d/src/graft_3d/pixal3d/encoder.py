"""The Pixal3D image conditioner: DINOv3 ViT tokens plus NAF-upsampled patch features back-projected onto the voxels
(ported from TencentARC/Pixal3D `DinoV3ProjFeatureExtractor` and `DinoV3ProjMultiViewFeatureExtractor`, MIT; see SOURCE.md).

For one stage, every view is resized to `image_size` (Lanczos) and encoded by DINOv3 (all tokens after the last layer,
layer-normed without affine weights, as TRELLIS.2 reads them). The global context is the class and register tokens; the
projected context of a voxel is the patch-feature map sampled at the voxel's projection, concatenated with the NAF map
of `upsample` pixels sampled at the same point when the stage takes it (2 x the width). Several views are averaged
(the release's `average` fusion). The file is the repackaged `dino_v3_L_naf` safetensors: DINOv3 ViT-L/16 under its
transformers names and NAF under `naf.`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch
import torch.nn as nn

from graft_3d.pixal3d import camera
from graft_3d.pixal3d.naf import NAF
from graft_3d.trellis2 import dino
from graft_core.components.attention import hf_impl
from graft_core.family.descriptor import file_identity
from graft_core.loading.meta import LoadError, assign_weights, empty_module
from graft_core.loading.state_dict import open_state_dict, read_header

LOADER = "graft_3d.pixal3d_encoder"
ARCH = "dinov3"
DTYPES = dino.DTYPES
MEAN = torch.tensor(dino.MEAN).view(1, 3, 1, 1)
STD = torch.tensor(dino.STD).view(1, 3, 1, 1)


def _shape(header: dict[str, Any], key: str) -> tuple[int, ...]:
    return tuple(getattr(header[key], "shape", header[key]))


def dino_config(header: dict[str, Any]) -> dict[str, Any]:
    """The DINOv3 ViT config of a header (widths from shapes; the rest as the official ViT-L/16 config)."""
    hidden, _, patch, _ = _shape(header, "embeddings.patch_embeddings.weight")
    layers = 1 + max(int(k.split(".")[1]) for k in header if k.startswith("layer."))
    return {"hidden_size": hidden, "num_hidden_layers": layers, "num_attention_heads": max(1, hidden // 64),
            "intermediate_size": _shape(header, "layer.0.mlp.up_proj.weight")[0], "patch_size": patch,
            "num_register_tokens": _shape(header, "embeddings.register_tokens")[1], "key_bias": "layer.0.attention.k_proj.bias" in header,
            "query_bias": "layer.0.attention.q_proj.bias" in header, "value_bias": "layer.0.attention.v_proj.bias" in header,
            "use_gated_mlp": "layer.0.mlp.gate_proj.weight" in header, "layer_norm_eps": 1e-5, "layerscale_value": 1.0, "rope_theta": 100.0,
            "pos_embed_rescale": 2.0, "proj_bias": True, "mlp_bias": True, "hidden_act": "gelu", "num_channels": 3}


def describe(path: Path, *, ref: g.ModelFileRef | None = None, dtype: str = "fp32") -> dict[str, Any]:
    header, _ = read_header(path)
    if "embeddings.register_tokens" not in header or "embeddings.patch_embeddings.weight" not in header:
        raise g.ModelLoadError(f"{path.name} is not a DINOv3 ViT file (no embeddings.register_tokens)")
    if dtype not in DTYPES:
        raise g.UserError(f"dtype must be one of {list(DTYPES)}, got {dtype!r}")
    identity = file_identity(ref, path) if ref is not None else str(path)
    nbytes = sum(torch.Size(t.shape).numel() for t in header.values()) * DTYPES[dtype].itemsize
    return {"loader": LOADER, "key": f"{LOADER}:{identity}:{dtype}", "arch": ARCH, "name": (ref.name if ref else None) or path.name,
            "bytes": nbytes, "path": str(path), "sha256": identity, "dtype": dtype, "config": dino_config(header),
            "naf": any(k.startswith("naf.") for k in header)}


class Pixal3DEncoder(nn.Module):
    def __init__(self, config: dict[str, Any], with_naf: bool):
        super().__init__()
        from transformers import DINOv3ViTConfig, DINOv3ViTModel

        cfg = DINOv3ViTConfig(**config)
        cfg._attn_implementation = hf_impl()
        self.dino = DINOv3ViTModel(cfg)
        self.naf = NAF() if with_naf else None
        self.patch, self.registers = int(config["patch_size"]), int(config["num_register_tokens"])


@g.model_loader(LOADER)
def load_encoder(descriptor: dict[str, Any]) -> nn.Module:
    module = empty_module(lambda: Pixal3DEncoder(descriptor["config"], bool(descriptor.get("naf"))))
    expected = {"dino." + k for k in module.dino.state_dict()}
    state = {}
    for k, v in open_state_dict(descriptor["path"]).items():
        if k.startswith("naf."):
            if module.naf is not None:
                state[k] = v.float()
            continue
        if "dino." + k not in expected and f"dino.model.{k}" in expected:  # transformers 4.56 names -> the module's
            k = f"model.{k}"
        state["dino." + k] = v.to(DTYPES[descriptor["dtype"]]) if v.is_floating_point() else v
    try:
        assign_weights(module, state, device="cpu")
    except LoadError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'DINOv3 + NAF')}: {err}") from err
    return module.eval().requires_grad_(False)


@torch.no_grad()
def condition(enc: Pixal3DEncoder, images: torch.Tensor, c2w: torch.Tensor, fov: torch.Tensor, mesh_scale: float, *, grid: int,
              coords: torch.Tensor | None, upsample: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`(global [1, 1 + registers, C], projected [N, C or 2C])` for `images [V, 3, S, S]` (0..1, on the encoder's device)
    seen by cameras `c2w [V, 4, 4]` / `fov [V]`, at the cells `coords [N, 3]` of a `grid`^3 lattice (all cells, in x, y, z
    order, when None). `upsample` > 0 adds the NAF map of that size (0: patch features only)."""
    if upsample and enc.naf is None:
        raise g.UserError("this stage takes NAF-upsampled features, but the encoder file has no NAF weights (use the dino_v3_L_naf file)")
    device = images.device
    size = int(images.shape[-1])
    n = size // enc.patch
    tokens = dino.features(enc.dino, (images - MEAN.to(device)) / STD.to(device))  # [V, L, C] float32
    glob = tokens[:, : 1 + enc.registers]
    patches = tokens[:, 1 + enc.registers :].reshape(images.shape[0], n, n, -1).permute(0, 3, 1, 2)  # [V, C, n, n]
    points = camera.grid_points(grid, coords, mesh_scale).to(device)
    total = None
    for v in range(images.shape[0]):
        xy = camera.project(points, c2w[v], float(fov[v]), size)
        feat = camera.sample(patches[v : v + 1], xy)
        if upsample:
            hr = enc.naf.sample(images[v : v + 1], patches[v : v + 1], (int(upsample), int(upsample)), xy)
            feat = torch.cat([feat, hr.to(feat.dtype)], dim=-1)
        total = feat if total is None else total + feat
    return glob.mean(dim=0, keepdim=True), total / images.shape[0]
