"""Loading MOSS-SoundEffect's files: the DiT (safetensors, fp32 in the release, held in bf16 by default) and the DAC VAE (a pickle,
read weights-only through the shared policy: a file that holds anything but tensors and plain numbers is refused)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_music.moss_sfx import dac, dit

DIT_LOADER = "graft_music.moss_sfx_dit"
VAE_LOADER = "graft_music.moss_sfx_vae"
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def dit_config(path: Path) -> tuple[dict[str, Any], str]:
    """(configuration, tensor prefix) from the header only. Raises g.ModelLoadError for another file."""
    from graft_core.toolkit.weights import read_header

    try:
        tensors, _ = read_header(path)
        shapes = {k: tuple(v.shape) for k, v in tensors.items()}
        prefix = dit.is_moss_dit(shapes)
        if prefix is None:
            raise KeyError("the tensors of MOSS-SoundEffect's DiT (patch_embedding, condition_embedder, blocks.N.attn1 / attn2)")
        return dit.config_from_shapes(shapes, prefix), prefix
    except (KeyError, ValueError, OSError) as err:
        raise g.ModelLoadError(f"{path.name}: not a MOSS-SoundEffect DiT ({err})") from err


@g.model_loader(DIT_LOADER)
def load_dit(descriptor: dict) -> torch.nn.Module:
    from graft_core.toolkit.weights import open_state_dict

    path = Path(descriptor["path"])
    cfg, prefix = dit_config(path)
    state = {k[len(prefix):]: v for k, v in open_state_dict(path).items() if k.startswith(prefix)}
    try:
        return dit.build(cfg, state, DTYPES.get(str(descriptor.get("dtype")), torch.bfloat16))
    except ValueError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', path.name)}: {err}") from err


def read_vae(path: Path, name: str = "") -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """The state dict and the kwargs of the release's DAC pickle, read weights-only (no code of the file runs)."""
    from graft_core.toolkit.weights import load_pickled

    data = load_pickled(path, name or path.name, mmap=True)
    if not isinstance(data, dict) or not isinstance(data.get("state_dict"), dict):
        raise g.ModelLoadError(f"{name or path.name}: not the MOSS-SoundEffect DAC file (expected a state_dict and its metadata)")
    meta = data.get("metadata") or {}
    kwargs = meta.get("kwargs") if isinstance(meta, dict) else None
    return data["state_dict"], dict(kwargs or {})


@g.model_loader(VAE_LOADER)
def load_vae(descriptor: dict) -> torch.nn.Module:
    path = Path(descriptor["path"])
    state, kwargs = read_vae(path, descriptor.get("name", ""))
    try:
        net = dac.build(state, kwargs, torch.float32)
    except (KeyError, ValueError) as err:
        raise g.ModelLoadError(f"{descriptor.get('name', path.name)}: not the MOSS-SoundEffect DAC decoder ({err})") from err
    return net
