"""SenseNova U1.6 files (header only) and the model loader.

Files, as stored: the ComfyUI single files (Comfy-Org/SenseNova-U1: int8 ConvRot in `comfy_quant` layers, bf16), the
release's Hugging Face folder (sensenova/SenseNova-U1.6-8B-MoT: bf16 shards, config and tokenizer) and its GGUF files
(sensenova/SenseNova-U1.6-8B-MoT-GGUF, which stay GGUF). All of them use the release's module names; a `diffusion_model.` or
`model.diffusion_model.` prefix is taken off. Any other file is refused with a sentence.

The tokenizer is the release's (Qwen3's with the picture tokens): the folder's own files, else a folder
`sensenova-u1.6-tokenizer` beside a single file (where Graft installs the declared download), else the files beside it.
"""

from __future__ import annotations

import functools
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.sensenova_u16 import config as C
from graft_core.families.sensenova_u16.network import NetConfig, SenseNovaU16, config_from
from graft_core.family.descriptor import FILE_LABELS

LOADER = "graft_core.sensenova_u16"
PREFIXES = ("", "diffusion_model.", "model.diffusion_model.")
MARKERS = ("language_model.model.layers.0.self_attn.q_proj_mot_gen.weight", "language_model.model.norm_mot_gen.weight",
           "fm_modules.fm_head.conv1.weight", "fm_modules.vision_model_mot_gen.embeddings.patch_embedding.weight",
           "vision_model.embeddings.patch_embedding.weight", "language_model.lm_head.weight")
SKIPPED = (".comfy_quant", ".comfy_attention.config")
TOKENIZER_FOLDER = "sensenova-u1.6-tokenizer"
TOKENIZER_FILES = ("vocab.json", "merges.txt", "tokenizer_config.json", "added_tokens.json")
_STORAGE = {"auto": None, "bf16": torch.bfloat16, "fp8_e4m3fn": torch.float8_e4m3fn}
_LABELS = {**FILE_LABELS, "I8": "int8"}


class NotSenseNova(ValueError):
    pass


@dataclass(frozen=True)
class FileInfo:
    prefix: str
    layout: str  # file | folder | gguf
    storage: str  # how most of the decoder's linears are held: bf16, int8, q4_0, ...
    quant: str | None  # comfy_quant | scaled | gguf | None
    config: NetConfig


def network_name(key: str, prefix: str) -> str:
    return key[len(prefix):] if prefix and key.startswith(prefix) else key


def detect(header: dict[str, Any], layout: str = "file") -> FileInfo:
    for prefix in PREFIXES:
        if all(prefix + m in header for m in MARKERS):
            break
    else:
        if any(k.endswith(".mlp_mot_gen.gate_proj.weight") for k in header) and "fm_modules.fm_head.conv1.weight" not in header:
            raise NotSenseNova("a SenseNova language model without its picture modules (fm_modules, vision_model): load the whole "
                               "SenseNova U1.6 file")
        raise NotSenseNova("not a SenseNova U1.6 file (no language_model.model.layers.N.*_mot_gen, fm_modules.fm_head and vision_model)")
    names = {network_name(k, prefix): v for k, v in header.items() if k.startswith(prefix) and not k.endswith(SKIPPED)}
    if any(".experts." in k or k.endswith(".mlp.gate.weight") for k in names):
        raise NotSenseNova("a SenseNova mixture-of-experts model (A3B): this loader takes U1.6 8B-MoT")
    shapes = {k: tuple(int(s) for s in v.shape) for k, v in names.items()}
    kinds = Counter(str(getattr(v, "dtype", "")) for k, v in names.items() if ".layers." in k and k.endswith("_proj.weight"))
    top = kinds.most_common(1)[0][0] if kinds else "BF16"
    quant = "gguf" if layout == "gguf" else None
    if any(k.endswith(".comfy_quant") for k in header):
        quant = "comfy_quant"
    elif any(k.endswith(".weight_scale") for k in names) and quant is None:
        quant = "scaled"
    return FileInfo(prefix, layout, _LABELS.get(top, top.lower()), quant, config_from(shapes))


def inspect(path: str | Path) -> FileInfo:
    from graft_core.loading.state_dict import is_gguf, read_header

    path = Path(path)
    header, _ = read_header(path)
    return detect(header, "folder" if path.is_dir() else "gguf" if is_gguf(path) else "file")


def tokenizer_folder(path: str | Path) -> Path:
    """Where the tokenizer of a model file or folder is (module docstring); a sentence when there is none."""
    path = Path(path)
    places = [path] if path.is_dir() else [path.parent / TOKENIZER_FOLDER, path.parent]
    for place in places:
        if all((place / f).is_file() for f in TOKENIZER_FILES):
            return place
    raise g.UserError(f"{path.name}: the SenseNova U1.6 tokenizer is missing. Download 'SenseNova U1.6 tokenizer' in Graft (it goes in a folder "
                      f"{TOKENIZER_FOLDER} beside the model file), or put the release's {', '.join(TOKENIZER_FILES)} from "
                      "sensenova/SenseNova-U1.6-8B-MoT in such a folder")


@functools.lru_cache(maxsize=4)
def tokenizer(folder: str) -> Any:
    """The release's tokenizer (Qwen2Tokenizer from its vocab, merges and added tokens; its config's own code is not run)."""
    from transformers import Qwen2Tokenizer

    tok = Qwen2Tokenizer.from_pretrained(folder)
    for name in (C.IMG_START, C.IMG_END, C.IMG_CONTEXT, C.EOS):
        if tok.convert_tokens_to_ids(name) in (None, tok.unk_token_id):
            raise g.UserError(f"{folder}: the tokenizer has no {name} token: these are not SenseNova U1.6's tokenizer files")
    return tok


def build(path: str | Path, *, storage: str = "auto", compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu") -> nn.Module:
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.meta import empty_module
    from graft_core.loading.quant import load_quantized

    info = inspect(path)
    model = empty_module(lambda: SenseNovaU16(info.config))
    state = read_quant_state(path, prefixes=[info.prefix] if info.prefix else None)
    state = {network_name(k, info.prefix): v for k, v in state.items() if not k.endswith(SKIPPED)}
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=_STORAGE[storage])
    return model.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_network(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], storage=descriptor.get("weight_dtype", "auto"))
