"""Loading the YuE2 language model folder: the network on the meta device, then the file's tensors assigned."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_music.yue2.network import Config, YuE2
from graft_music.yue2.tokenizer import YuE2Tokenizer

LOADER = "graft_music.yue2"
_ITEMSIZE = {"bf16": 2, "fp16": 2, "fp32": 4}


def shards(folder: Path) -> list[Path]:
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise g.ModelLoadError(f"{folder.name}: no .safetensors file in the YuE2 folder")
    return files


def header_shapes(folder: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.loading.state_dict import read_header

    shapes: dict[str, tuple[int, ...]] = {}
    for path in shards(folder):
        tensors, _ = read_header(path)
        shapes.update({k: tuple(v.shape) for k, v in tensors.items()})
    return shapes


def read_config(folder: Path) -> dict[str, Any]:
    path = folder / "config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def check_folder(folder: Path) -> tuple[Config, int]:
    """The network config and its parameter count, from the headers; raises ModelLoadError for anything else."""
    try:
        shapes = header_shapes(folder)
        cfg = Config.from_shapes(shapes, read_config(folder))
    except (KeyError, ValueError, OSError) as err:
        raise g.ModelLoadError(f"{folder.name}: not a YuE2 model folder ({err})") from err
    if not (folder / "qwen.tiktoken").is_file():
        raise g.ModelLoadError(f"{folder.name}: the folder has no qwen.tiktoken (the YuE2 text tokenizer)")
    return cfg, sum(math.prod(s) for s in shapes.values())


@lru_cache(maxsize=4)
def tokenizer(path: str) -> YuE2Tokenizer:
    return YuE2Tokenizer(path)


@g.model_loader(LOADER)
def load(descriptor: dict[str, Any]) -> YuE2:
    from graft_core.family.descriptor import torch_dtype
    from graft_core.loading.state_dict import open_state_dict

    folder = Path(descriptor["path"])
    dtype = torch_dtype(descriptor.get("dtype", "bf16"))
    state: dict[str, torch.Tensor] = {}
    for path in shards(folder):
        state.update(open_state_dict(path, dtype=dtype))
    cfg = Config.from_shapes({k: tuple(v.shape) for k, v in state.items()}, read_config(folder))
    with torch.device("meta"):
        module = YuE2(cfg)
    want = module.state_dict()
    missing, unexpected = sorted(set(want) - set(state)), sorted(set(state) - set(want))
    if missing or unexpected:
        raise g.ModelLoadError(f"{descriptor.get('name', folder.name)}: does not match the YuE2 layout "
                               f"(missing {missing[:3]}, unexpected {unexpected[:3]})")
    module.load_state_dict(state, assign=True)
    return module.eval().requires_grad_(False)


def nbytes(params: int, dtype: str) -> int:
    return params * _ITEMSIZE[dtype]
