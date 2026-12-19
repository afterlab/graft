"""Hunyuan3D 2.1 checkpoints: one file, three networks (DiT, ShapeVAE, DINOv2 conditioner).

Reads the single-file safetensors layout (`model.*`, `vae.*`, `conditioner.main_image_encoder.model.*`) and the
release's pickled `.ckpt` (a dict of three state dicts `model`, `vae`, `conditioner`) through torch's weights-only
loader (tensors and plain containers only; no code runs). Configs come from the shapes (config.py). Each network has its
own loader, so the model manager loads, offloads and frees them one at a time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch
import torch.nn as nn

from graft_3d.hunyuan3d.config import DINO_PREFIX, PARTS, Conventions, DiTConfig, VAEConfig, dino_config, dit_config, vae_config
from graft_3d.hunyuan3d.dit import ShapeDiT
from graft_3d.hunyuan3d.vae import ShapeVAE
from graft_core.components.attention import hf_impl
from graft_core.family.descriptor import component, file_identity
from graft_core.loading.meta import LoadError, assign_weights, empty_module
from graft_core.loading.state_dict import open_state_dict, read_header

ARCH = "hunyuan3d"
VAE_ARCH = "hunyuan3d_vae"
DINO_ARCH = "dinov2"
LOADERS = {"dit": "graft_3d.hunyuan3d.dit", "vae": "graft_3d.hunyuan3d.vae", "dino": "graft_3d.hunyuan3d.dinov2"}
ARCHS = {"dit": ARCH, "vae": VAE_ARCH, "dino": DINO_ARCH}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
PICKLE_SUFFIXES = (".ckpt", ".pt", ".pth", ".bin")


def is_pickle(path: Path) -> bool:
    return Path(path).suffix.lower() in PICKLE_SUFFIXES


def _flatten(obj: Any) -> dict[str, torch.Tensor]:
    """The release's `{"model": sd, "vae": sd, "conditioner": sd}` (or an already flat state dict) as one prefixed dict."""
    if not isinstance(obj, dict):
        raise g.ModelLoadError(f"the checkpoint holds a {type(obj).__name__}, not a state dict")
    if all(isinstance(v, torch.Tensor) for v in obj.values()):
        return dict(obj)
    out: dict[str, torch.Tensor] = {}
    for top, part in obj.items():
        if isinstance(part, dict):
            out.update({f"{top}.{k}": v for k, v in part.items() if isinstance(v, torch.Tensor)})
    return out


def _pickled(path: Path) -> dict[str, torch.Tensor]:
    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    except Exception as err:  # noqa: BLE001 - any refusal of the weights-only loader is a load error
        raise g.ModelLoadError(f"{path.name}: not a weights-only checkpoint ({err})") from err
    return _flatten(obj)


def shapes_of(path: Path) -> dict[str, tuple[int, ...]]:
    """Every tensor's shape (safetensors: header only; a pickle: memory-mapped, no tensor data read)."""
    if is_pickle(path):
        return {k: tuple(v.shape) for k, v in _pickled(path).items()}
    header, _ = read_header(path)
    return {k: tuple(v.shape) for k, v in header.items()}


def split(shapes: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The prefixed shapes split per network (prefix removed); a network the file lacks is left out."""
    out: dict[str, dict[str, Any]] = {}
    for part, prefix in PARTS.items():
        sub = {k[len(prefix):]: v for k, v in shapes.items() if k.startswith(prefix)}
        if sub:
            out[part] = sub
    return out


def is_hunyuan3d(shapes: dict[str, Any]) -> bool:
    return "model.x_embedder.weight" in shapes and "model.blocks.0.attn2.to_k.weight" in shapes and "vae.post_kl.weight" in shapes


def describe(path: Path, *, ref: g.ModelFileRef | None = None, dtype: str = "auto", conv: Conventions | None = None) -> dict[str, dict[str, Any]]:
    """Descriptors of the three networks of one Hunyuan3D 2.1 file (nothing is loaded)."""
    path = Path(path)
    parts = split(shapes_of(path))
    missing = [p for p in PARTS if p not in parts]
    if missing:
        raise g.ModelLoadError(f"{path.name} is not a Hunyuan3D 2.1 shape checkpoint (no {', '.join(missing)} weights); "
                               "the shape model file holds the DiT, the ShapeVAE and the DINOv2 conditioner")
    if dtype == "auto":
        dtype = "fp16" if torch.cuda.is_available() else "fp32"
    if dtype not in DTYPES:
        raise g.UserError(f"dtype must be auto or one of {list(DTYPES)}, got {dtype!r}")
    conv = conv or Conventions()
    configs = {"dit": dit_config(parts["dit"], conv).to_json(), "vae": vae_config(parts["vae"], conv).to_json(), "dino": dino_config(parts["dino"])}
    identity = file_identity(ref, path) if ref is not None else str(path)
    ref = ref or g.ModelFileRef(path=path, sha256=None, name=path.name, kind="mesh_model", arch=ARCH)
    out = {}
    for part in PARTS:
        nbytes = sum(torch.Size(s).numel() for s in parts[part].values()) * DTYPES[dtype].itemsize
        # The conventions are part of the key: a probe variant never shares a cached module with the default.
        tag = "" if conv == Conventions() else ":" + ",".join(f"{k}={v}" for k, v in conv.to_json().items())
        d = component(LOADERS[part], part, ref=ref, path=path, identity=identity + tag, dtype=dtype, arch=ARCHS[part], nbytes=nbytes,
                      options={"config": configs[part]})
        out[part] = {**d, "part": part}
    return out


def _state(descriptor: dict[str, Any]) -> dict[str, torch.Tensor]:
    path = Path(descriptor["path"])
    prefix = PARTS[descriptor["part"]]
    full = _pickled(path) if is_pickle(path) else open_state_dict(path, prefixes=[prefix])
    return {k[len(prefix):]: v for k, v in full.items() if k.startswith(prefix)}


def _assign(module: nn.Module, state: dict[str, torch.Tensor], descriptor: dict[str, Any]) -> nn.Module:
    try:
        assign_weights(module, state, device="cpu", dtype=DTYPES[descriptor["dtype"]])
    except LoadError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'Hunyuan3D')}: {err}") from err
    return module.eval().requires_grad_(False)


def dit_network(config: dict[str, Any]) -> nn.Module:
    return ShapeDiT(DiTConfig.from_json(config))


def vae_network(config: dict[str, Any]) -> nn.Module:
    return ShapeVAE(VAEConfig.from_json(config))


def dino_network(config: dict[str, Any]) -> nn.Module:
    from transformers import Dinov2Config, Dinov2Model

    cfg = Dinov2Config(**config)
    cfg._attn_implementation = hf_impl()
    return Dinov2Model(cfg)


_DINO_NAMES = (("attention.attention.query.", "attention.q_proj."), ("attention.attention.key.", "attention.k_proj."),
               ("attention.attention.value.", "attention.v_proj."), ("attention.output.dense.", "attention.o_proj."))


def dino_rename(state: dict[str, Any], expected: set[str]) -> dict[str, Any]:
    """Checkpoint names (transformers 4.x Dinov2: `attention.attention.query`, ...) to the module's."""
    out = {}
    for k, v in state.items():
        if k not in expected:
            for old, new in _DINO_NAMES:
                if old in k and k.replace(old, new) in expected:
                    k = k.replace(old, new)
                    break
        out[k] = v
    return out


@g.model_loader(LOADERS["dit"])
def load_dit(descriptor: dict[str, Any]) -> nn.Module:
    module = empty_module(lambda: dit_network(descriptor["config"]))
    return _assign(module, _state(descriptor), descriptor)


@g.model_loader(LOADERS["vae"])
def load_vae(descriptor: dict[str, Any]) -> nn.Module:
    module = empty_module(lambda: vae_network(descriptor["config"]))
    return _assign(module, _state(descriptor), descriptor)


@g.model_loader(LOADERS["dino"])
def load_dino(descriptor: dict[str, Any]) -> nn.Module:
    module = empty_module(lambda: dino_network(descriptor["config"]))
    state = dino_rename(_state(descriptor), set(module.state_dict().keys()))
    return _assign(module, state, descriptor)


__all__ = ["ARCH", "DINO_PREFIX", "describe", "is_hunyuan3d", "shapes_of", "split"]
