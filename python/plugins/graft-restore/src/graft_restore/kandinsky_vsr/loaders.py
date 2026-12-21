"""Kandinsky 6.0 VSR folders: the descriptors of the SR transformer, the latent upscaler bank and the KVAE from their headers
and config files, and the three model loaders.

The bundle folder is the release's Diffusers layout (transformer/, latent_upscaler/, scheduler/, model_index.json); the
KVAE comes from its own folder (the bf16 copy, vae/ of the GGUF repository) or from the bundle's vae/. The transformer's
time embedding, modulations, pooled bias and norm scales stay float32; everything else computes in the chosen dtype.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch
import torch.nn as nn

from graft_core.toolkit.descriptors import auto_dtype
from graft_core.toolkit.weights import LoadError, assign_weights, empty_module, open_state_dict, read_header
from graft_restore.kandinsky_vsr import config as C
from graft_restore.kandinsky_vsr.upscaler import unused

ARCH = "kandinsky_vsr"
UPSCALER_ARCH = "kandinsky_vsr_upscaler"
VAE_ARCH = "kandinsky_vsr_vae"
DIT_LOADER = "graft_restore.kandinsky_vsr.dit"
UPSCALER_LOADER = "graft_restore.kandinsky_vsr.upscaler"
VAE_LOADER = "graft_restore.kandinsky_vsr.kvae"
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_FP32 = ("time_embeddings.", "pooled_bias", "out_layer.modulation.")


def kept_fp32(key: str) -> bool:
    """Transformer tensors that stay float32 (the release's _keep_in_fp32_modules, and the norm scales it stores in float32)."""
    return key.startswith(_FP32) or ".visual_modulation." in key or key.endswith(("query_norm.weight", "key_norm.weight"))


def _shapes(path: Path) -> dict[str, tuple[int, ...]]:
    header, _ = read_header(path)
    return {k: tuple(t.shape) for k, t in header.items()}


def _find(folder: Path, rel: str, what: str) -> Path:
    for p in (folder / rel, folder / Path(rel).name):
        if p.is_file():
            return p
    raise g.ModelLoadError(f"{folder.name} has no {what} ({rel})")


def _descriptor(loader: str, arch: str, name: str, path: Path, identity: str, dtype: str, nbytes: int, **extra: Any) -> dict[str, Any]:
    return {"loader": loader, "key": f"{loader}:{identity}:{dtype}", "arch": arch, "name": name, "bytes": nbytes, "path": str(path),
            "sha256": identity, "dtype": dtype, **extra}


def describe(folder: g.ModelDirRef | str | Path, vae: g.ModelDirRef | str | Path | None = None, dtype: str = "auto") -> dict[str, dict]:
    """The three descriptors ("model", "upscaler", "vae") of a bundle folder and, when given, a KVAE folder."""
    root = Path(getattr(folder, "path", folder))
    name = getattr(folder, "name", None) or root.name
    identity = getattr(folder, "sha256", None) or str(root)
    dt = auto_dtype(dtype, DTYPES)
    size = DTYPES[dt].itemsize
    tpath = root / C.TRANSFORMER
    if not tpath.is_file():
        raise g.ModelLoadError(f"{name} has no transformer ({C.TRANSFORMER}): pick the Kandinsky 6.0 VSR bundle folder")
    upath = root / C.UPSCALER
    if not upath.is_file():
        raise g.ModelLoadError(f"{name} has no latent upscaler bank ({C.UPSCALER})")
    try:
        shapes = _shapes(tpath)
        dit = C.dit_config(shapes, C._json(root / "transformer" / "config.json"))
        pf = C.piflow_config(C._json(root / "scheduler" / "scheduler_config.json"))
        if pf.n_grid != dit.n_grid:
            raise ValueError(f"the scheduler has {pf.n_grid} grid points and the transformer {dit.n_grid}")
        ushapes = _shapes(upath)
        up = C.upscaler_config(ushapes, C._json(root / "latent_upscaler" / "config.json"))
    except (KeyError, ValueError) as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    if vae is None:
        if not (root / C.VAE).is_file():
            raise g.ModelLoadError(f"{name} has no vae/ folder: pick the Kandinsky VSR VAE folder in vae")
        vroot, vname, vid = root, name, identity + ":vae"
    else:
        vroot = Path(getattr(vae, "path", vae))
        vname = getattr(vae, "name", None) or vroot.name
        vid = getattr(vae, "sha256", None) or str(vroot)
    vpath = _find(vroot, C.VAE, "KVAE weights")
    try:
        vshapes = _shapes(vpath)
        kv = C.kvae_config(vshapes, C._json(vpath.parent / "config.json"))
    except (KeyError, ValueError) as err:
        raise g.ModelLoadError(f"{vname}: {err}") from err
    count = lambda s, keep=lambda k: True: sum(torch.Size(v).numel() for k, v in s.items() if keep(k))  # noqa: E731
    dit_bytes = sum(torch.Size(v).numel() * (4 if kept_fp32(k) else size) for k, v in shapes.items())
    return {
        "model": _descriptor(DIT_LOADER, ARCH, name, tpath, identity, dt, dit_bytes, config=dit.to_json(), piflow=pf.to_json()),
        "upscaler": _descriptor(UPSCALER_LOADER, UPSCALER_ARCH, name, upath, identity, dt, count(ushapes, lambda k: not unused(k, up)) * size,
                                config=up.to_json()),
        "vae": _descriptor(VAE_LOADER, VAE_ARCH, vname, vpath, vid, dt, count(vshapes) * size, config=kv.to_json()),
    }


def _assign(module: nn.Module, state: dict[str, torch.Tensor], name: str) -> nn.Module:
    try:
        assign_weights(module, state, device="cpu")
    except LoadError as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    return module.eval().requires_grad_(False)


def load_dit_from(path: str | Path, cfg: C.DiTConfig, dtype: torch.dtype, name: str = "Kandinsky VSR") -> nn.Module:
    from graft_restore.kandinsky_vsr.dit import SRTransformer

    module = empty_module(lambda: SRTransformer(cfg))
    state = {k: v.to(torch.float32 if kept_fp32(k) else dtype) for k, v in open_state_dict(path).items()}
    return _assign(module, state, name)


def load_upscaler_from(path: str | Path, cfg: C.UpscalerConfig, dtype: torch.dtype, name: str = "Kandinsky VSR") -> nn.Module:
    from graft_restore.kandinsky_vsr.upscaler import UpscalerBank

    module = empty_module(lambda: UpscalerBank(cfg))
    state = {k: v.to(dtype) for k, v in open_state_dict(path).items() if not unused(k, cfg)}
    return _assign(module, state, f"{name} latent upscaler")


def load_vae_from(path: str | Path, cfg: C.KVAEConfig, dtype: torch.dtype, name: str = "Kandinsky VSR VAE") -> nn.Module:
    from graft_restore.kandinsky_vsr.kvae import KVAE

    module = empty_module(lambda: KVAE(cfg))
    state = {k: v.to(dtype) for k, v in open_state_dict(path).items()}
    return _assign(module, state, name)


@g.model_loader(DIT_LOADER)
def load_dit(descriptor: dict[str, Any]) -> nn.Module:
    return load_dit_from(descriptor["path"], C.DiTConfig.from_json(descriptor["config"]), DTYPES[descriptor["dtype"]],
                         descriptor.get("name", "Kandinsky VSR"))


@g.model_loader(UPSCALER_LOADER)
def load_upscaler(descriptor: dict[str, Any]) -> nn.Module:
    return load_upscaler_from(descriptor["path"], C.UpscalerConfig.from_json(descriptor["config"]), DTYPES[descriptor["dtype"]],
                              descriptor.get("name", "Kandinsky VSR"))


@g.model_loader(VAE_LOADER)
def load_vae(descriptor: dict[str, Any]) -> nn.Module:
    return load_vae_from(descriptor["path"], C.KVAEConfig.from_json(descriptor["config"]), DTYPES[descriptor["dtype"]],
                         descriptor.get("name", "Kandinsky VSR VAE"))
