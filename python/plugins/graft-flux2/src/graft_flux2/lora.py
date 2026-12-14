"""LoRA targets of the FLUX.2 transformer (`FamilySpec.lora`): every live module under its diffusers name, plus the
reference (BFL / ComfyUI / kohya) names traced row by row through diffusers' FLUX.2 converter, as the FLUX.1 index does
(`graft_core.loras.targets`): each tensor of the base file's key list is replaced by a column of row codes, the converter
runs on those, and each converted tensor's codes say which source rows it holds. So a fused `img_attn.qkv` adapter lands
on `to_q` / `to_k` / `to_v`, `linear1` on the fused QKV + MLP projection and `final_layer.adaLN_modulation.1` on
`norm_out.linear` with scale and shift swapped, with nothing written by hand. Files: diffusers / ai-toolkit names
(`transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj`), ComfyUI / BFL names (`diffusion_model.double_blocks.0.img_attn.qkv`),
kohya (`lora_unet_double_blocks_0_img_attn_qkv`); LoRA, LoCon, LoHa, LoKr, DoRA through the shared engine. Text encoder
adapters are not applied (Qwen3 LoRA targets are not part of this family yet).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from graft_core.loading.state_dict import read_header, strip_prefixes
from graft_core.loras import targets as t

_CODE = 1 << 20  # row codes: key index * _CODE + row (exact in float64)


def trace_rows(table: dict[str, tuple[int, ...]], convert: Any = None) -> dict[str, list[tuple[str, int, int, int]]]:
    """Reference module -> [(diffusers module, target row, source row, count)] through `convert` (FLUX.2's by default)."""
    if convert is None:
        from graft_flux2.network import convert

    keys = sorted(table)
    probes = {}
    for i, key in enumerate(keys):
        rows = table[key][0] if table[key] else 1
        probes[key] = (torch.arange(rows, dtype=torch.float64) + i * _CODE).reshape(rows, 1)
    out: dict[str, list[tuple[str, int, int, int]]] = {}
    for new_key, codes in convert(dict(probes)).items():
        if not new_key.endswith(".weight") or codes.dim() != 2 or codes.shape[1] != 1:
            continue
        flat = codes.flatten().long().numpy()
        breaks = np.flatnonzero(np.diff(flat) != 1) + 1
        for start, end in zip(np.concatenate(([0], breaks)), np.concatenate((breaks, [len(flat)])), strict=True):
            src_key = keys[int(flat[start]) // _CODE]
            if src_key.endswith(".weight"):
                out.setdefault(src_key[: -len(".weight")], []).append(
                    (new_key[: -len(".weight")], int(start), int(flat[start]) % _CODE, int(end - start)))
    return out


def transformer_index(table: dict[str, tuple[int, ...]], network: Any = None) -> t.ComponentIndex:
    """`network`: the family's network module (`build`, `config_from_shapes`, `convert`); FLUX.2's by default."""
    if network is None:
        from graft_flux2 import network

    shapes = t.weight_shapes(network.build(network.config_from_shapes(table)))
    index = t.direct_index("transformer", shapes)
    for ref, runs in trace_rows(table, network.convert).items():
        by_target: dict[str, list[tuple[int, int, int]]] = {}
        for module, dst, src, n in runs:
            by_target.setdefault(module, []).append((dst, src, n))
        targets = [t.Target("transformer", m, shapes[m], tuple(parts)) for m, parts in by_target.items() if m in shapes]
        if not targets:
            continue
        rows = max(src + n for parts in by_target.values() for _, src, n in parts)
        if len(targets) == 1 and targets[0].runs == ((0, 0, rows),) and targets[0].shape[0] == rows:
            targets = [t.Target("transformer", targets[0].module, targets[0].shape, None)]
        index.add((ref,), t.Source(rows, targets))
    return index


def model_index(arch: str, base: Path) -> t.ComponentIndex:
    from graft_flux2.network import PREFIXES

    def build_index() -> t.ComponentIndex:
        header, _ = read_header(base)
        return transformer_index({k: tuple(v.shape) for k, v in strip_prefixes(header, PREFIXES).items()})

    return t._cached(t._model_key(arch, base), build_index)


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(arch, base)}
