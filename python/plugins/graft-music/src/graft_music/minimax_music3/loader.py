"""Loading the MiniMax Music 3 text encoder and DiT files: the network on the meta device, the file's tensors (quantised
linears as they are, via graft_core's quant loader) assigned after the layout conversion."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_music.minimax_music3 import dit as mdit
from graft_music.minimax_music3 import lm as mlm
from graft_music.minimax_music3.tokenizer import Tokenizer

LM_LOADER = "graft_music.minimax_music3_lm"
DIT_LOADER = "graft_music.minimax_music3_dit"


def header_shapes(path: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.toolkit.weights import read_header

    tensors, _ = read_header(path)
    return {k: tuple(v.shape) for k, v in tensors.items()}


def lm_config(path: Path) -> mlm.Config:
    from graft_core.toolkit.text import encoder_refused

    try:
        shapes = header_shapes(path)
        if mlm.layout(shapes) == "unknown":
            raise encoder_refused(path.name, path, "MiniMax Music 3 needs its own text encoder file here")
        if "tokenizer_json" not in shapes:
            raise ValueError("the file carries no tokenizer (tokenizer_json)")
        return mlm.Config.from_shapes(mlm.canonical_shapes(shapes))
    except (KeyError, ValueError, OSError) as err:
        raise g.ModelLoadError(f"{path.name}: not a MiniMax Music 3 text encoder ({err})") from err


def dit_config(path: Path) -> mdit.Config:
    try:
        shapes = header_shapes(path)
        if mdit.layout(shapes) != "single":
            raise ValueError("expected the single-file DiT names (diffusion_transformer.*, latent_conditioners.*)")
        return mdit.Config.from_shapes(shapes)
    except (KeyError, ValueError, OSError) as err:
        raise g.ModelLoadError(f"{path.name}: not a MiniMax Music 3 DiT ({err})") from err


@lru_cache(maxsize=2)
def tokenizer(path: str) -> Tokenizer:
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        data = f.get_tensor("tokenizer_json").numpy().tobytes()
    return Tokenizer(data)


def _assign(module: torch.nn.Module, state: dict[str, Any], dtype: torch.dtype, name: str) -> None:
    from graft_core.toolkit.weights import load_quantized

    try:
        load_quantized(module, state, device="cpu", compute_dtype=dtype)
    except Exception as err:  # LoadError and shape mismatches name the file
        raise g.ModelLoadError(f"{name}: {err}") from err


@g.model_loader(LM_LOADER)
def load_lm(descriptor: dict[str, Any]) -> mlm.MusicLM:
    from graft_core.toolkit.weights import read_quant_state
    from graft_core.toolkit.descriptors import torch_dtype

    path = Path(descriptor["path"])
    cfg = lm_config(path)
    state = mlm.convert(read_quant_state(path))
    with torch.device("meta"):
        module = mlm.MusicLM(cfg)
    _assign(module, state, torch_dtype(descriptor.get("dtype", "bf16")), descriptor.get("name", path.name))
    return module.eval().requires_grad_(False)


@g.model_loader(DIT_LOADER)
def load_dit(descriptor: dict[str, Any]) -> mdit.MusicDiT:
    from graft_core.toolkit.weights import read_quant_state
    from graft_core.toolkit.descriptors import torch_dtype

    path = Path(descriptor["path"])
    cfg = dit_config(path)
    state = mdit.convert(read_quant_state(path))
    with torch.device("meta"):
        module = mdit.MusicDiT(cfg)
    _assign(module, state, torch_dtype(descriptor.get("dtype", "bf16")), descriptor.get("name", path.name))
    return module.eval().requires_grad_(False)
