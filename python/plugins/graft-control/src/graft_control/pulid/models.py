"""PuLID files: what a file is, the node-side modules (IDFormer, EVA02-CLIP vision tower, face parser) and the
sampler-side entries (SDXL cross-attention layers, FLUX cross attentions).

- SDXL (`pulid_sdxl`): `id_adapter.*` (IDFormer) + `id_adapter_attn_layers.<n>.id_to_k` / `id_to_v` (every `attn2`
  of the UNet, IP-Adapter numbering) -> an `IpLayers` entry through the identity-layers loader;
- FLUX.1 (`pulid_flux`): `pulid_encoder.*` (IDFormer) + `pulid_ca.<i>.*` (20 cross attentions: double blocks 0, 2, ..., 18
  then single blocks 0, 4, ..., 36) -> a `PulidCa` entry through `graft_control.pulid_ca`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_core.loading.state_files import read_state_dict
from graft_control.face import parsing
from graft_control.ipadapter import identity as idw
from graft_control.ipadapter.records import PULID_FLUX, PULID_SDXL
from graft_control.loaders.controlnet import file_hash, manager_key
from graft_control.loaders.ipadapter import DTYPES
from graft_control.preprocess import common as c
from graft_control.pulid import eva
from graft_control.pulid.encoders import IDFormer, PulidCa, idformer_config

CA_LOADER = "graft_control.pulid_ca"
ENCODER_TAG, EVA_TAG, PARSER_TAG = "graft_control.pulid_idformer", "graft_control.pulid_eva", "face_bisenet"
LAYOUT = {PULID_SDXL: ("sdxl", "id_adapter.", "id_adapter_attn_layers."), PULID_FLUX: ("flux1", "pulid_encoder.", "pulid_ca.")}

# Registry badges for the safetensors releases (plugin header rules: kind, arch).
g.model_rule("identity_adapter", arch="sdxl", subtype="pulid", description="PuLID for SDXL (IDFormer + cross-attention layers)",
             tensors=[{"name": "id_adapter.latents"}, {"name": "id_adapter_attn_layers.1.id_to_k.weight"}])
g.model_rule("identity_adapter", arch="flux1", subtype="pulid", description="PuLID for FLUX.1 (IDFormer + cross attentions)",
             tensors=[{"name": "pulid_encoder.latents"}, {"name": "pulid_ca.0.to_q.weight"}])
g.model_rule("clip_vision", subtype="eva02_clip", description="EVA02-CLIP (vision tower, PuLID's face encoder)",
             tensors=[{"name": "visual.patch_embed.proj.weight", "shape": [1024, 3, 14, 14]}, {"name": "visual.blocks.0.attn.inner_attn_ln.weight"}])


def family_of(shapes: dict[str, tuple[int, ...]]) -> str | None:
    for family, (_, enc, layers) in LAYOUT.items():
        if f"{enc}latents" in shapes and any(k.startswith(layers) for k in shapes):
            return family
    return None


def describe(path: str | Path, *, sha256: str | None, name: str, cuda: bool, layer_dtype: str | None = None) -> dict[str, Any]:
    """Descriptors of a PuLID file: `family`, `encoder` (IDFormer, node side: fp16 for SDXL, bf16 for FLUX on CUDA, else
    fp32) and `layers` (sampler side, the network's compute dtype: fp16 SDXL, bf16 FLUX)."""
    path = Path(path)
    shapes = idw.shapes_of(path)
    family = family_of(shapes)
    if family is None:
        raise g.UserError(f"{name} is not a PuLID file (SDXL id_adapter / FLUX pulid_encoder layout)")
    arch, enc, layers = LAYOUT[family]
    enc_dtype = ("fp16" if family == PULID_SDXL else "bf16") if cuda else "fp32"
    identity = file_hash(path, sha256)
    enc_shapes = {k[len(enc):]: s for k, s in shapes.items() if k.startswith(enc)}
    encoder = {"arch": arch, "name": name, "path": str(path), "prefix": enc, "dtype": enc_dtype,
               "key": manager_key(identity, enc_dtype, ENCODER_TAG), "config": idformer_config(enc_shapes)}
    if family == PULID_SDXL:
        table = idw.layer_table(shapes, layers, "id_to_k", "id_to_v")
        layer_d = idw.layers_descriptor(path, sha256=sha256, family=family, arch=arch, prefix=layers, names=("id_to_k", "id_to_v"),
                                        table=table, dtype=layer_dtype or "fp16", name=name)
    else:
        count = 1 + max(int(k[len(layers):].split(".")[0]) for k in shapes if k.startswith(layers))
        inner, dim = shapes[f"{layers}0.to_q.weight"]
        kv_dim = shapes[f"{layers}0.to_kv.weight"][1]
        dtype = layer_dtype or "bf16"
        layer_d = {"arch": arch, "name": name, "path": str(path), "file": {"sha256": identity, "path": str(path)}, "family": family,
                   "loader": CA_LOADER, "key": manager_key(identity, dtype, CA_LOADER), "dtype": dtype, "prefix": layers,
                   "token_dim": kv_dim, "bytes": count * (2 * dim + 2 * kv_dim + dim * inner + kv_dim * 2 * inner + inner * dim)
                   * DTYPES[dtype].itemsize, "config": {"count": count, "dim": dim, "kv_dim": kv_dim, "inner": inner}}
    return {"family": family, "arch": arch, "encoder": encoder, "layers": layer_d}


@g.model_loader(CA_LOADER)
def load_pulid_ca(descriptor: dict[str, Any]) -> PulidCa:
    cfg = descriptor["config"]
    module = idw.empty_module(lambda: PulidCa(cfg["count"], cfg["dim"], cfg["kv_dim"], cfg["inner"]))
    state = {f"layers.{k}": v for k, v in idw.sub_state(idw.read_state(descriptor["path"]), descriptor["prefix"]).items()}
    return idw.assign(module, state, descriptor["dtype"], f"{descriptor.get('name', 'PuLID')} (cross attentions)")


def load_encoder(d: dict[str, Any]) -> IDFormer:
    module = idw.empty_module(lambda: IDFormer(**d["config"]))
    return idw.assign(module, idw.sub_state(idw.read_state(d["path"]), d["prefix"]), d["dtype"], f"{d['name']} (IDFormer)")


def eva_state(path: str | Path) -> dict[str, torch.Tensor]:
    """The vision tower's tensors (`visual.` stripped; files of the tower alone are taken as they are), rotary tables dropped."""
    state = idw.read_state(path)
    if any(k.startswith("visual.") for k in state):
        state = idw.sub_state(state, "visual.")
    return {k: v for k, v in state.items() if not eva.is_rope_buffer(k)}


def eva_descriptor(path: str | Path, *, sha256: str | None, name: str, dtype: str) -> dict[str, Any]:
    state = eva_state(path)
    if "patch_embed.proj.weight" not in state or "blocks.0.attn.inner_attn_ln.weight" not in state:
        raise g.UserError(f"{name} is not an EVA02-CLIP model (visual.patch_embed, sub-LN attention)")
    return {"name": name, "path": str(path), "dtype": dtype, "key": manager_key(file_hash(Path(path), sha256), dtype, EVA_TAG),
            "config": eva.config_from_shapes({k: tuple(v.shape) for k, v in state.items()})}


def load_eva(d: dict[str, Any]) -> eva.EvaVision:
    module = idw.empty_module(lambda: eva.EvaVision(**d["config"]))
    return idw.assign(module, eva_state(d["path"]), d["dtype"], f"{d['name']} (EVA02-CLIP vision)")


def parser_entry(ctx: g.Context, ref: g.ModelFileRef, residency: str):
    """The face parser (BiSeNet) as a model-manager entry."""
    return c.manager_entry(ctx, ref, PARSER_TAG, lambda p: parsing.build(read_state_dict(p)), residency=residency)
