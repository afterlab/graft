"""Loading the Hunyuan3D 2.1 paint folder (multi-view + reference UNet, KL VAE) and a DINOv2 folder.

The UNet and VAE weights are pickled state dicts in the release (`diffusion_pytorch_model.bin`): they are read with torch's
weights-only loader (tensors and plain containers only, no code runs), memory-mapped; a `.safetensors` twin is used when
present. Configs come from the folder's `config.json` files plus the tensor shapes. Each network has its own loader, so the
model manager loads, offloads and frees them one at a time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch
import torch.nn as nn

from graft_3d.hunyuan3d.paint.config import ARCH, DINO_ARCH, VAE_ARCH, is_paint_folder, read_json, unet_config, weight_file
from graft_3d.hunyuan3d.paint.unet import PaintNet
from graft_core.components.attention import hf_impl
from graft_core.family.descriptor import component, file_identity
from graft_core.loading.meta import LoadError, assign_weights, empty_module
from graft_core.loading.state_dict import open_state_dict, read_header

LOADERS = {"paint": "graft_3d.hunyuan3d.paint.unet", "vae": "graft_3d.hunyuan3d.paint.vae", "dino": "graft_3d.hunyuan3d.paint.dinov2"}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
# diffusers < 0.14 attention names in the release's VAE
_VAE_NAMES = ((".query.", ".to_q."), (".key.", ".to_k."), (".value.", ".to_v."), (".proj_attn.", ".to_out.0."))


def state_dict(path: Path) -> dict[str, torch.Tensor]:
    path = Path(path)
    if path.suffix == ".safetensors":
        return open_state_dict(path)
    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    except Exception as err:  # noqa: BLE001 - any refusal of the weights-only loader is a load error
        raise g.ModelLoadError(f"{path.name}: not a weights-only checkpoint ({err})") from err
    if not isinstance(obj, dict):
        raise g.ModelLoadError(f"{path.name} holds a {type(obj).__name__}, not a state dict")
    return {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}


def shapes_of(path: Path) -> dict[str, tuple[int, ...]]:
    path = Path(path)
    if path.suffix == ".safetensors":
        return {k: tuple(v.shape) for k, v in read_header(path)[0].items()}
    return {k: tuple(v.shape) for k, v in state_dict(path).items()}


def is_paint_unet(shapes: dict[str, Any]) -> bool:
    return all(k in shapes for k in ("unet.learned_text_clip_albedo", "unet.learned_text_clip_mr", "unet_dual.conv_in.weight",
                                     "unet.image_proj_model_dino.proj.weight"))


def configs(folder: Path, shapes: dict[str, tuple[int, ...]]) -> dict[str, Any]:
    raw = read_json(Path(folder) / "unet" / "config.json")
    return {"main": unet_config(raw, shapes, "unet."), "dual": unet_config(raw, shapes, "unet_dual."),
            "dino_dim": int(shapes["unet.image_proj_model_dino.proj.weight"][1]),
            "text_tokens": int(shapes["unet.learned_text_clip_albedo"][0])}


def _dtype(dtype: str) -> str:
    if dtype == "auto":
        dtype = "fp16" if torch.cuda.is_available() else "fp32"
    if dtype not in DTYPES:
        raise g.UserError(f"dtype must be auto or one of {list(DTYPES)}, got {dtype!r}")
    return dtype


def describe(folder: Path, *, ref: g.ModelFileRef | None = None, dtype: str = "auto") -> dict[str, dict[str, Any]]:
    """Descriptors of the paint UNets and the VAE of one release folder (nothing is loaded)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise g.UserError(f"{folder.name}: pick the Hunyuan3D 2.1 paint folder (hunyuan3d-paintpbr-v2-1), not a file")
    if not is_paint_folder(folder):
        raise g.ModelLoadError(f"{folder.name}: not a Hunyuan3D 2.1 paint folder (model_index.json is missing or names another pipeline)")
    dtype = _dtype(dtype)
    unet_path, vae_path = weight_file(folder, "unet"), weight_file(folder, "vae")
    shapes = shapes_of(unet_path)
    if not is_paint_unet(shapes):
        raise g.ModelLoadError(f"{unet_path.name} in {folder.name}: not the Hunyuan3D 2.1 paint UNet (no learned material prompts / reference UNet)")
    vae_cfg = read_json(folder / "vae" / "config.json") or {}
    identity = file_identity(ref, folder) if ref is not None and ref.sha256 else str(folder)
    ref = ref or g.ModelFileRef(path=folder, sha256=None, name=folder.name, kind="mesh_model", arch=ARCH)
    size = DTYPES[dtype].itemsize
    unet_bytes = sum(torch.Size(s).numel() for s in shapes.values()) * size
    vae_bytes = max(1, vae_path.stat().st_size // 4) * size
    paint = component(LOADERS["paint"], "paint", ref=ref, path=unet_path, identity=identity, dtype=dtype, arch=ARCH, nbytes=unet_bytes,
                      options={"config": configs(folder, shapes), "folder": str(folder)})
    vae = component(LOADERS["vae"], "vae", ref=ref, path=vae_path, identity=identity, dtype=dtype, arch=VAE_ARCH, nbytes=vae_bytes,
                    options={"config": {k: v for k, v in vae_cfg.items() if not k.startswith("_")}, "folder": str(folder)})
    return {"paint": {**paint, "part": "paint"}, "vae": {**vae, "part": "vae"}}


def describe_dino(folder: Path, *, ref: g.ModelFileRef | None = None, dtype: str = "auto") -> dict[str, Any]:
    folder = Path(folder)
    cfg = read_json(folder / "config.json") if folder.is_dir() else None
    if not cfg or cfg.get("model_type") != "dinov2":
        raise g.ModelLoadError(f"{folder.name}: not a DINOv2 Hugging Face folder (config.json with model_type dinov2)")
    weights = sorted(folder.glob("*.safetensors"))
    if not weights:
        raise g.ModelLoadError(f"{folder.name}: no .safetensors weights (the folder's model.safetensors)")
    dtype = _dtype(dtype)
    n = sum(torch.Size(v.shape).numel() for w in weights for v in read_header(w)[0].values())
    identity = file_identity(ref, folder) if ref is not None and ref.sha256 else str(folder)
    ref = ref or g.ModelFileRef(path=folder, sha256=None, name=folder.name, kind="image_encoder", arch=DINO_ARCH)
    keep = {k: v for k, v in cfg.items() if not k.startswith("_") and k not in ("architectures", "transformers_version", "torch_dtype", "model_type")}
    d = component(LOADERS["dino"], "dino", ref=ref, path=weights[0], identity=identity, dtype=dtype, arch=DINO_ARCH,
                  nbytes=n * DTYPES[dtype].itemsize, options={"config": keep, "files": [str(w) for w in weights]})
    return {**d, "part": "dino"}


def _assign(module: nn.Module, state: dict[str, torch.Tensor], descriptor: dict[str, Any]) -> nn.Module:
    try:
        assign_weights(module, state, device="cpu", dtype=DTYPES[descriptor["dtype"]])
    except LoadError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'Hunyuan3D paint')}: {err}") from err
    return module.eval().requires_grad_(False)


def paint_network(config: dict[str, Any]) -> PaintNet:
    return PaintNet(config["main"], config["dual"], dino_dim=int(config["dino_dim"]), text_tokens=int(config["text_tokens"]))


def vae_network(config: dict[str, Any]) -> nn.Module:
    from diffusers import AutoencoderKL

    return AutoencoderKL.from_config(dict(config))


def vae_rename(state: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in state.items():
        if ".attentions." in k:
            for old, new in _VAE_NAMES:
                k = k.replace(old, new)
        out[k] = v
    return out


def dino_convert(state: dict[str, Any], expected: set[str]) -> dict[str, Any]:
    """transformers 4.x DINOv2 names to the module's: attention names (shape loader's rename) and the SwiGLU MLP
    (`mlp.weights_in` = gate then up, chunked on the output axis; `mlp.weights_out` = `mlp.down_proj`). Values may be
    tensors or shapes."""
    from graft_3d.hunyuan3d.loaders import dino_rename

    out = {}
    for k, v in dino_rename(state, expected).items():
        if ".mlp.weights_in." in k:
            gate, up = k.replace(".weights_in.", ".gate_proj."), k.replace(".weights_in.", ".up_proj.")
            if isinstance(v, torch.Tensor):
                out[gate], out[up] = v.chunk(2, dim=0)
            else:
                half = (v[0] // 2, *v[1:])
                out[gate], out[up] = half, half
        elif ".mlp.weights_out." in k:
            out[k.replace(".weights_out.", ".down_proj.")] = v
        else:
            out[k] = v
    return out


def dino_network(config: dict[str, Any]) -> nn.Module:
    from transformers import Dinov2Config, Dinov2Model

    cfg = Dinov2Config(**config)
    cfg._attn_implementation = hf_impl()
    return Dinov2Model(cfg)


@g.model_loader(LOADERS["paint"])
def load_paint(descriptor: dict[str, Any]) -> nn.Module:
    module = empty_module(lambda: paint_network(descriptor["config"]))
    return _assign(module, state_dict(Path(descriptor["path"])), descriptor)


@g.model_loader(LOADERS["vae"])
def load_vae(descriptor: dict[str, Any]) -> nn.Module:
    module = empty_module(lambda: vae_network(descriptor["config"]))
    return _assign(module, vae_rename(state_dict(Path(descriptor["path"]))), descriptor)


@g.model_loader(LOADERS["dino"])
def load_dino(descriptor: dict[str, Any]) -> nn.Module:
    module = empty_module(lambda: dino_network(descriptor["config"]))
    state: dict[str, torch.Tensor] = {}
    for f in descriptor.get("files") or [descriptor["path"]]:
        state.update(open_state_dict(Path(f)))
    state = dino_convert(state, set(module.state_dict().keys()))
    return _assign(module, state, descriptor)
