"""Overtone files: what a header says (base or small, the sizes) and the loader that builds the network from it.

A file is the network's tensors in fp16 with `arch` ("base" or "small") and `sample_rate` in its metadata; the release also ships a JSON
beside each (`overtone-base.json`). The sizes come from the tensor shapes; a JSON next to the file adds the one thing shapes cannot say
(the time window of the attention) and must agree with the shapes, so that a file is never paired with another one's config.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_core.toolkit.descriptors import file_identity
from graft_core.toolkit.weights import LoadError, assign_weights, empty_module, open_state_dict, read_header
from graft_restore.overtone.network import Config, build

LOADER = "graft_restore.overtone.network"
ARCH = "overtone"
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
_MARKERS = ("t_embedder.mlp.0.weight", "blocks.0.attn_f.qkv.weight", "blocks.0.adaLN.1.weight", "freq_pos", "stem.weight")


def is_overtone(shapes: dict[str, tuple[int, ...]]) -> bool:
    return all(k in shapes for k in _MARKERS) and ("down_low.weight" in shapes or "down3.weight" in shapes)


def config_from_shapes(shapes: dict[str, tuple[int, ...]], time_window: tuple[int, int] | None = None) -> Config:
    """The sizes of the network a file holds, from its tensor shapes. Raises KeyError / ValueError for another file."""
    dim = shapes["blocks.0.attn_f.proj.weight"][0]
    head_dim = shapes["blocks.0.attn_f.q_norm.weight"][0]
    depth = 1 + max(int(k.split(".")[1]) for k in shapes if k.startswith("blocks.") and k.split(".")[1].isdigit())
    common = dict(dim=dim, depth=depth, num_heads=dim // head_dim, ffn_dim=shapes["blocks.0.mlp.w3.weight"][1],
                  t_emb_dim=shapes["t_embedder.mlp.0.weight"][0], in_channels=shapes["head.weight"][0], time_window=time_window)
    if "down_low.weight" in shapes:
        tokens = shapes["freq_pos"][1]
        low, rest = divmod((tokens - 32) * 8, 3)
        if rest or not 0 < low < 256 or low % 8:
            raise ValueError(f"the {tokens} frequency tokens of freq_pos do not make a split of 256 bins")
        return Config(arch="base", c1=shapes["stem.weight"][0], c2=shapes["down1.weight"][0], low_split_256=low,
                      use_gate="gate_head.weight" in shapes, **common)
    if shapes["freq_pos"][1] != 32:
        raise ValueError(f"{shapes['freq_pos'][1]} frequency tokens, the small model has 32")
    return Config(arch="small", base_ch=shapes["stem.weight"][0], **common)


def read_config(path: Path) -> Config:
    """The configuration of an Overtone file; raises g.ModelLoadError with a sentence for any other file."""
    try:
        header, meta = read_header(path)
        shapes = {k: tuple(v.shape) for k, v in header.items()}
        if not is_overtone(shapes):
            raise KeyError("the tensors of Overtone (t_embedder, stem, freq_pos, blocks.N.attn_f / attn_t, down_low or down3)")
        window = None
        sibling = path.with_suffix(".json")
        written = json.loads(sibling.read_text(encoding="utf-8")) if sibling.is_file() else None
        if written is not None:
            window = tuple(written["time_window"]) if written.get("time_window") else None
        cfg = config_from_shapes(shapes, window)
        if meta.get("arch") and meta["arch"] != cfg.arch:
            raise ValueError(f"its metadata says {meta['arch']}, its tensors are {cfg.arch}")
        if written is not None:
            for key, value in cfg.to_json().items():
                if key in written and written[key] != value:
                    raise ValueError(f"{sibling.name} says {key} = {written[key]}, the tensors say {value}: these are not files of one release")
        return cfg
    except (KeyError, ValueError, OSError, json.JSONDecodeError, g.ModelLoadError) as err:
        if isinstance(err, g.ModelLoadError):
            raise
        raise g.ModelLoadError(f"{path.name}: not an Overtone model ({err})") from err


def describe(path: Path, ref: g.ModelFileRef | None = None, dtype: str = "auto") -> dict[str, Any]:
    path = Path(path)
    cfg = read_config(path)
    if dtype not in ("auto", *DTYPES):
        raise g.UserError(f"dtype must be auto or one of {list(DTYPES)}, got {dtype!r}")
    dt = "fp32" if dtype == "auto" else dtype  # 30 million weights: the release computes in float32, bf16 is the card's option
    identity = file_identity(ref, path) if ref is not None else str(path)
    count = sum(torch.Size(v.shape).numel() for v in read_header(path)[0].values())
    return {"loader": LOADER, "key": f"{LOADER}:{identity}:{dt}", "arch": ARCH, "name": (ref.name if ref else None) or path.name,
            "bytes": count * DTYPES[dt].itemsize, "path": str(path), "sha256": identity, "dtype": dt, "config": cfg.to_json()}


def load_from(path: str | Path, cfg: Config, dtype: torch.dtype, name: str = "Overtone") -> torch.nn.Module:
    module = empty_module(lambda: build(cfg))
    try:
        assign_weights(module, open_state_dict(path), device="cpu", dtype=dtype)
    except LoadError as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    return module.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load(descriptor: dict[str, Any]) -> torch.nn.Module:
    return load_from(descriptor["path"], Config.from_json(descriptor["config"]), DTYPES[descriptor["dtype"]], descriptor.get("name", "Overtone"))
