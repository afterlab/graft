"""Tensor names of XLabs FLUX ControlNets (reference BFL naming) mapped onto diffusers' `FluxControlNetModel`.

XLabs files hold `img_in`, `txt_in`, `time_in`, `vector_in`, `guidance_in` (dev), `double_blocks.*` (and in some
releases `single_blocks.*`), `controlnet_blocks.*`, `pos_embed_input` (the hint-token projection) and
`input_hint_block.<i>` (eight 3x3 convolutions with SiLU between them, three of stride 2, on the pixels). The
diffusers module has the same pieces: `x_embedder`, `context_embedder`, `time_text_embed.*`,
`transformer_blocks.*`, `single_transformer_blocks.*`, `controlnet_blocks.*`, `controlnet_x_embedder` and an
`input_hint_block` (`ControlNetConditioningEmbedding`: `conv_in`, six `blocks`, `conv_out`, SiLU between).

The block map below is the same one diffusers' FLUX transformer converter applies (fused qkv split in three, the
single blocks' `linear1` split into q, k, v and the MLP input); the hint convolutions are matched by order, the
first to `conv_in`, the last to `conv_out`, the rest to `blocks` in order. The caller compares the result with
the module's own tensor names and shapes and reports every file tensor left unmatched and every module tensor
left unfilled.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import torch

TOP = {
    "img_in": "x_embedder",
    "txt_in": "context_embedder",
    "time_in.in_layer": "time_text_embed.timestep_embedder.linear_1",
    "time_in.out_layer": "time_text_embed.timestep_embedder.linear_2",
    "vector_in.in_layer": "time_text_embed.text_embedder.linear_1",
    "vector_in.out_layer": "time_text_embed.text_embedder.linear_2",
    "guidance_in.in_layer": "time_text_embed.guidance_embedder.linear_1",
    "guidance_in.out_layer": "time_text_embed.guidance_embedder.linear_2",
    "pos_embed_input": "controlnet_x_embedder",
}
DOUBLE = {
    "img_mod.lin": "norm1.linear",
    "txt_mod.lin": "norm1_context.linear",
    "img_attn.proj": "attn.to_out.0",
    "txt_attn.proj": "attn.to_add_out",
    "img_mlp.0": "ff.net.0.proj",
    "img_mlp.2": "ff.net.2",
    "txt_mlp.0": "ff_context.net.0.proj",
    "txt_mlp.2": "ff_context.net.2",
    "img_attn.norm.query_norm.scale": "attn.norm_q.weight",
    "img_attn.norm.key_norm.scale": "attn.norm_k.weight",
    "txt_attn.norm.query_norm.scale": "attn.norm_added_q.weight",
    "txt_attn.norm.key_norm.scale": "attn.norm_added_k.weight",
}
DOUBLE_SPLIT = {"img_attn.qkv": ("attn.to_q", "attn.to_k", "attn.to_v"),
                "txt_attn.qkv": ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj")}
SINGLE = {
    "modulation.lin": "norm.linear",
    "linear2": "proj_out",
    "norm.query_norm.scale": "attn.norm_q.weight",
    "norm.key_norm.scale": "attn.norm_k.weight",
}
SINGLE_SPLIT = {"linear1": ("attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp")}
_BLOCK = re.compile(r"^(double_blocks|single_blocks)\.(\d+)\.(.+)$")
_HINT = re.compile(r"^input_hint_block\.(\d+)\.(weight|bias)$")


def _leaf(name: str) -> tuple[str, str]:
    """`a.b.weight` -> (`a.b`, `weight`); norm scales are whole names in the tables."""
    stem, _, leaf = name.rpartition(".")
    return stem, leaf


def _split(t: torch.Tensor, sizes: list[int]) -> list[torch.Tensor]:
    return list(torch.split(t, sizes, dim=0))


def hint_order(names: list[str]) -> dict[int, str]:
    """Conv index of `input_hint_block.<i>` -> diffusers name (`conv_in`, `blocks.<j>`, `conv_out`) by order."""
    idx = sorted({int(m.group(1)) for n in names if (m := _HINT.match(n))})
    if len(idx) < 2:
        return {}
    return {i: "conv_in" if k == 0 else "conv_out" if k == len(idx) - 1 else f"blocks.{k - 1}" for k, i in enumerate(idx)}


def map_xlabs(state: Mapping[str, Any], hidden: int, mlp: int) -> tuple[dict[str, Any], list[str]]:
    """`(diffusers-named tensors, unmatched file names)`. `state` values may be tensors or shape-only meta tensors."""
    out: dict[str, Any] = {}
    unmatched: list[str] = []
    hints = hint_order(list(state))
    for name, t in state.items():
        stem, leaf = _leaf(name)
        if stem in TOP:
            out[f"{TOP[stem]}.{leaf}"] = t
        elif name.startswith("controlnet_blocks.") or name.startswith("controlnet_single_blocks."):
            out[name] = t
        elif (m := _HINT.match(name)) and int(m.group(1)) in hints:
            out[f"input_hint_block.{hints[int(m.group(1))]}.{m.group(2)}"] = t
        elif m := _BLOCK.match(name):
            kind, i, rest = m.groups()
            target = "transformer_blocks" if kind == "double_blocks" else "single_transformer_blocks"
            names, splits = (DOUBLE, DOUBLE_SPLIT) if kind == "double_blocks" else (SINGLE, SINGLE_SPLIT)
            rstem, rleaf = _leaf(rest)
            if rest in names:
                out[f"{target}.{i}.{names[rest]}"] = t
            elif rstem in names:
                out[f"{target}.{i}.{names[rstem]}.{rleaf}"] = t
            elif rstem in splits:
                parts = splits[rstem]
                sizes = [hidden] * 3 + ([mlp] if len(parts) == 4 else [])
                if t.shape[0] != sum(sizes):
                    unmatched.append(name)
                    continue
                for part, piece in zip(parts, _split(t, sizes)):
                    out[f"{target}.{i}.{part}.{rleaf}"] = piece
            else:
                unmatched.append(name)
        else:
            unmatched.append(name)
    return out, unmatched


def report(expected: Mapping[str, tuple[int, ...]], mapped: Mapping[str, Any], unmatched: list[str]) -> list[str]:
    """Problems of a mapping against a module's tensor shapes: unmatched file tensors, unfilled module tensors,
    shape mismatches. Empty when the file fills the module exactly."""
    lines = [f"unmatched file tensor {n}" for n in sorted(unmatched)]
    lines += [f"unfilled module tensor {n} {tuple(s)}" for n, s in sorted(expected.items()) if n not in mapped]
    lines += [f"unmatched file tensor {n}" for n in sorted(mapped) if n not in expected]
    lines += [f"shape of {n}: file {tuple(mapped[n].shape)}, module {tuple(s)}" for n, s in sorted(expected.items())
              if n in mapped and tuple(mapped[n].shape) != tuple(s)]
    return lines
