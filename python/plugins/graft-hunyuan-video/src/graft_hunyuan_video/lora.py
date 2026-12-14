"""LoRA targets of the HunyuanVideo 1.5 transformer (`FamilySpec.lora`): every live module under its own name (the
checkpoint's names, which the network keeps), plus the ComfyUI module names LoRA files for this model use
(`double_blocks.N.img_attn.qkv`, `img_mlp.0`, `img_mod.lin`, `time_in.in_layer`, `txt_in.individual_token_refiner.
blocks.N.self_attn.qkv` ...), each an alias of the module it names. Kohya underscored names resolve through the index.

Split names land in their rows of the fused module (`targets.split_into_fused` style `into` slices): the release's own
`double_blocks.N.img_attn_q` / `_k` / `_v` (LoRAs trained on the original checkpoint) and the diffusers
`HunyuanVideo15Transformer3DModel` names (diffusers and PEFT files): `transformer_blocks.N.attn.to_q` / `add_q_proj` ...,
`to_out.0`, `to_add_out`, `ff.net.0.proj`, `ff_context.net.2`, `norm1.linear`, the token refiner, the byT5 and image
projections, the time embedders, `proj_out`, and `norm_out.linear`, whose scale-first rows land swapped in the
shift-first `final_layer.adaLN_modulation.1` (the conversion script's order).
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


# network module -> its diffusers name (regex on the dotted module path), for modules that map whole.
_TB, _RB = r"transformer_blocks.\1", r"context_embedder.token_refiner.refiner_blocks.\1"
TO_DIFFUSERS = (
    (re.compile(r"^double_blocks\.(\d+)\.img_attn_proj$"), _TB + ".attn.to_out.0"),
    (re.compile(r"^double_blocks\.(\d+)\.txt_attn_proj$"), _TB + ".attn.to_add_out"),
    (re.compile(r"^double_blocks\.(\d+)\.img_mlp\.fc1$"), _TB + ".ff.net.0.proj"),
    (re.compile(r"^double_blocks\.(\d+)\.img_mlp\.fc2$"), _TB + ".ff.net.2"),
    (re.compile(r"^double_blocks\.(\d+)\.txt_mlp\.fc1$"), _TB + ".ff_context.net.0.proj"),
    (re.compile(r"^double_blocks\.(\d+)\.txt_mlp\.fc2$"), _TB + ".ff_context.net.2"),
    (re.compile(r"^double_blocks\.(\d+)\.img_mod\.linear$"), _TB + ".norm1.linear"),
    (re.compile(r"^double_blocks\.(\d+)\.txt_mod\.linear$"), _TB + ".norm1_context.linear"),
    (re.compile(r"^txt_in\.individual_token_refiner\.blocks\.(\d+)\.self_attn_proj$"), _RB + ".attn.to_out.0"),
    (re.compile(r"^txt_in\.individual_token_refiner\.blocks\.(\d+)\.mlp\.fc1$"), _RB + ".ff.net.0.proj"),
    (re.compile(r"^txt_in\.individual_token_refiner\.blocks\.(\d+)\.mlp\.fc2$"), _RB + ".ff.net.2"),
    (re.compile(r"^txt_in\.individual_token_refiner\.blocks\.(\d+)\.adaLN_modulation\.1$"), _RB + ".norm_out.linear"),
    (re.compile(r"^txt_in\.input_embedder$"), "context_embedder.proj_in"),
    (re.compile(r"^txt_in\.t_embedder\.mlp\.0$"), "context_embedder.time_text_embed.timestep_embedder.linear_1"),
    (re.compile(r"^txt_in\.t_embedder\.mlp\.2$"), "context_embedder.time_text_embed.timestep_embedder.linear_2"),
    (re.compile(r"^txt_in\.c_embedder\.linear_([12])$"), r"context_embedder.time_text_embed.text_embedder.linear_\1"),
    (re.compile(r"^byt5_in\.fc([123])$"), r"context_embedder_2.linear_\1"),
    (re.compile(r"^vision_in\.proj\.1$"), "image_embedder.linear_1"),
    (re.compile(r"^vision_in\.proj\.3$"), "image_embedder.linear_2"),
    (re.compile(r"^time_in\.mlp\.0$"), "time_embed.timestep_embedder.linear_1"),
    (re.compile(r"^time_in\.mlp\.2$"), "time_embed.timestep_embedder.linear_2"),
    (re.compile(r"^time_r_in\.mlp\.0$"), "time_embed.timestep_embedder_r.linear_1"),
    (re.compile(r"^time_r_in\.mlp\.2$"), "time_embed.timestep_embedder_r.linear_2"),
    (re.compile(r"^img_in\.proj$"), "x_embedder.proj"),
    (re.compile(r"^final_layer\.linear$"), "proj_out"),
)
# fused network module (suffix) -> the split names files use for its thirds: (prefix template, parts)
_SPLITS = (
    (re.compile(r"^double_blocks\.(\d+)\.img_attn_qkv$"), ("double_blocks.{}.img_attn_q", "double_blocks.{}.img_attn_k", "double_blocks.{}.img_attn_v")),
    (re.compile(r"^double_blocks\.(\d+)\.txt_attn_qkv$"), ("double_blocks.{}.txt_attn_q", "double_blocks.{}.txt_attn_k", "double_blocks.{}.txt_attn_v")),
    (re.compile(r"^double_blocks\.(\d+)\.img_attn_qkv$"), ("transformer_blocks.{}.attn.to_q", "transformer_blocks.{}.attn.to_k",
                                                         "transformer_blocks.{}.attn.to_v")),
    (re.compile(r"^double_blocks\.(\d+)\.txt_attn_qkv$"), ("transformer_blocks.{}.attn.add_q_proj", "transformer_blocks.{}.attn.add_k_proj",
                                                         "transformer_blocks.{}.attn.add_v_proj")),
    (re.compile(r"^txt_in\.individual_token_refiner\.blocks\.(\d+)\.self_attn_qkv$"),
     ("context_embedder.token_refiner.refiner_blocks.{}.attn.to_q", "context_embedder.token_refiner.refiner_blocks.{}.attn.to_k",
      "context_embedder.token_refiner.refiner_blocks.{}.attn.to_v")),
)
FINAL_MOD = "final_layer.adaLN_modulation.1"


def diffusers_names(modules: list[str]) -> dict[str, str]:
    """diffusers name -> network module, for every module that maps whole."""
    out: dict[str, str] = {}
    for m in modules:
        for rx, repl in TO_DIFFUSERS:
            if rx.match(m):
                out[rx.sub(repl, m)] = m
                break
    return out


def transformer_index(table: dict[str, tuple[int, ...]]) -> t.ComponentIndex:
    from graft_hunyuan_video.network import build, config_from_shapes, fused_shapes

    shapes = t.weight_shapes(build(config_from_shapes(fused_shapes(table))))
    index = t.direct_index("transformer", shapes)

    def whole(module: str) -> t.Source:
        return t.Source(shapes[module][0], [t.Target("transformer", module, shapes[module])])

    for alias, module in comfy_names(list(shapes)).items():
        index.add((alias,), whole(module))
    for alias, module in diffusers_names(list(shapes)).items():
        index.add((alias,), whole(module))
    for module, shape in shapes.items():
        for rx, parts in _SPLITS:
            m = rx.match(module)
            if not m:
                continue
            n = shape[0] // len(parts)
            for i, part in enumerate(parts):
                index.add((part.format(m.group(1)),), t.Source(n, [t.Target("transformer", module, shape, into=(i * n, n))]))
    if FINAL_MOD in shapes:
        shape = shapes[FINAL_MOD]
        half = shape[0] // 2
        index.add(("norm_out.linear",), t.Source(shape[0], [t.Target("transformer", FINAL_MOD, shape, runs=((0, half, half), (half, 0, half)))]))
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
