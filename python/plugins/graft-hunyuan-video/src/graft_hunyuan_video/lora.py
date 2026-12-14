"""LoRA targets of the HunyuanVideo 1.5 transformer (`FamilySpec.lora`): every live module under its own name (the
checkpoint's names, which the network keeps), plus the ComfyUI module names LoRA files for this model use
(`double_blocks.N.img_attn.qkv`, `img_mlp.0`, `img_mod.lin`, `time_in.in_layer`, `txt_in.individual_token_refiner.
blocks.N.self_attn.qkv` ...), each an alias of the module it names. Kohya underscored names resolve through the index.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from graft_core.loading.state_dict import read_header
from graft_core.loras import targets as t

# network module -> its ComfyUI name (regex on the dotted module path).
TO_COMFY = (
    (re.compile(r"^(double_blocks\.\d+)\.(img|txt)_attn_(qkv|proj)$"), r"\1.\2_attn.\3"),
    (re.compile(r"^(double_blocks\.\d+)\.(img|txt)_mlp\.fc1$"), r"\1.\2_mlp.0"),
    (re.compile(r"^(double_blocks\.\d+)\.(img|txt)_mlp\.fc2$"), r"\1.\2_mlp.2"),
    (re.compile(r"^(double_blocks\.\d+)\.(img|txt)_mod\.linear$"), r"\1.\2_mod.lin"),
    (re.compile(r"^(time_in|time_r_in|txt_in\.t_embedder)\.mlp\.0$"), r"\1.in_layer"),
    (re.compile(r"^(time_in|time_r_in|txt_in\.t_embedder)\.mlp\.2$"), r"\1.out_layer"),
    (re.compile(r"^txt_in\.c_embedder\.linear_1$"), "txt_in.c_embedder.in_layer"),
    (re.compile(r"^txt_in\.c_embedder\.linear_2$"), "txt_in.c_embedder.out_layer"),
    (re.compile(r"^(txt_in\.individual_token_refiner\.blocks\.\d+)\.self_attn_(qkv|proj)$"), r"\1.self_attn.\2"),
    (re.compile(r"^(txt_in\.individual_token_refiner\.blocks\.\d+)\.mlp\.fc1$"), r"\1.mlp.0"),
    (re.compile(r"^(txt_in\.individual_token_refiner\.blocks\.\d+)\.mlp\.fc2$"), r"\1.mlp.2"),
)


def comfy_names(modules: list[str]) -> dict[str, str]:
    """ComfyUI name -> network module, for every module that has a different ComfyUI name."""
    out: dict[str, str] = {}
    for m in modules:
        for rx, repl in TO_COMFY:
            if rx.match(m):
                out[rx.sub(repl, m)] = m
                break
    return out


def transformer_index(table: dict[str, tuple[int, ...]]) -> t.ComponentIndex:
    from graft_hunyuan_video.network import build, config_from_shapes, fused_shapes

    shapes = t.weight_shapes(build(config_from_shapes(fused_shapes(table))))
    index = t.direct_index("transformer", shapes)
    for alias, module in comfy_names(list(shapes)).items():
        index.add((alias,), t.Source(shapes[module][0], [t.Target("transformer", module, shapes[module])]))
    return index


def model_index(arch: str, base: Path) -> t.ComponentIndex:
    from graft_hunyuan_video.network import strip

    def build_index() -> t.ComponentIndex:
        header, _ = read_header(base)
        table, _prefix = strip({k: tuple(v.shape) for k, v in header.items()})
        return transformer_index(table)

    return t._cached(t._model_key(arch, base), build_index)


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(arch, base)}
