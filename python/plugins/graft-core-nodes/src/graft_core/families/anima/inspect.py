"""Header-only facts of an Anima diffusion model file: key prefix, config from shapes, storage format.

Layouts: the release files (`net.*`), single-file exports of Civitai merges (`model.diffusion_model.*`, as written by the
usual checkpoint tools, the DiT only) and `diffusion_model.*` / bare keys. A Cosmos-Predict2 DiT without Anima's LLM adapter
is refused with its reason. Training-state tensors of the original Cosmos code (`pos_embedder.*`, `accum_*`,
`*._extra_state`, `logvar.*`) are ignored.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graft_core.families.anima.network import AdapterConfig, AnimaConfig

PREFIXES = ("model.diffusion_model.net.", "model.diffusion_model.", "diffusion_model.", "net.")
_IGNORED = re.compile(r"(^|\.)(pos_embedder\.|accum_|logvar\.)|_extra_state$")
_FORMATS = {"F8_E4M3": "fp8_e4m3fn", "F8_E5M2": "fp8_e5m2", "BF16": "bf16", "F16": "fp16", "F32": "fp32"}


class NotAnima(ValueError):
    """The file is not an Anima diffusion model."""


@dataclass(frozen=True)
class AnimaFileInfo:
    prefix: str
    config: AnimaConfig
    storage: str  # dominant format of the 2-D weights
    formats: dict[str, int]
    ignored: tuple[str, ...]  # training-state keys left out


def prefix_of(keys) -> str:
    keys = list(keys)
    for p in PREFIXES:
        if any(k.startswith(p + "x_embedder.") for k in keys):
            return p
    return ""


def is_ignored(key: str) -> bool:
    return bool(_IGNORED.search(key))


def _shape(info: Any) -> tuple[int, ...]:
    shape = getattr(info, "shape", info)
    return tuple(int(d) for d in shape)


def config_from_shapes(shapes: Mapping[str, Any]) -> AnimaConfig:
    """The network config from the (prefix-free) tensor shapes; only what shapes cannot tell (RoPE scale, epsilons) is fixed."""
    s = {k: _shape(v) for k, v in shapes.items()}

    def need(key: str) -> tuple[int, ...]:
        if key not in s:
            raise NotAnima(f"no {key}: not a Cosmos-Predict2 / Anima DiT")
        return s[key]

    dim, features = need("x_embedder.proj.1.weight")
    head_dim = need("blocks.0.self_attn.q_norm.weight")[0]
    layers = 1 + max(int(m.group(1)) for k in s if (m := re.match(r"blocks\.(\d+)\.", k)))
    out_features = need("final_layer.linear.weight")[0]
    if features % 4 or out_features % 4:
        raise NotAnima(f"x_embedder takes {features} and final_layer gives {out_features} features: not a 1x2x2-patch Cosmos DiT")
    adapter = None
    if "llm_adapter.embed.weight" in s:
        vocab, adim = s["llm_adapter.embed.weight"]
        ahead = need("llm_adapter.blocks.0.cross_attn.q_norm.weight")[0]
        alayers = 1 + max(int(m.group(1)) for k in s if (m := re.match(r"llm_adapter\.blocks\.(\d+)\.", k)))
        adapter = AdapterConfig(dim=adim, source_dim=need("llm_adapter.blocks.0.cross_attn.k_proj.weight")[1], layers=alayers,
                                heads=adim // ahead, vocab=vocab, mlp=need("llm_adapter.blocks.0.mlp.0.weight")[0],
                                self_attention="llm_adapter.blocks.0.self_attn.q_proj.weight" in s)
    return AnimaConfig(in_channels=features // 4 - 1, out_channels=out_features // 4, dim=dim, heads=dim // head_dim, head_dim=head_dim,
                       layers=layers, mlp=need("blocks.0.mlp.layer1.weight")[0], context_dim=need("blocks.0.cross_attn.k_proj.weight")[1],
                       adaln_lora=need("blocks.0.adaln_modulation_self_attn.1.weight")[0], adapter=adapter)


def inspect_header(header: Mapping[str, Any]) -> AnimaFileInfo:
    prefix = prefix_of(header)
    table = {k[len(prefix):]: v for k, v in header.items() if k.startswith(prefix)}
    ignored = tuple(sorted(k for k in table if is_ignored(k)))
    table = {k: v for k, v in table.items() if k not in ignored}
    cfg = config_from_shapes(table)
    if cfg.adapter is None:
        raise NotAnima("a Cosmos-Predict2 DiT without Anima's LLM adapter (llm_adapter.*): plain Cosmos-Predict2 files "
                       "(T5-XXL conditioning) are not supported")
    if cfg.in_channels != 16 or cfg.out_channels != 16:
        raise NotAnima(f"{cfg.in_channels} latent channels in, {cfg.out_channels} out; Anima works on the 16-channel Qwen-Image latent")
    dtypes = [str(getattr(v, "dtype", "")) for v in table.values()]
    formats = dict(Counter(_FORMATS.get(d, d.lower()) for d in dtypes))
    weights = Counter(_FORMATS.get(str(getattr(v, "dtype", "")), "") for k, v in table.items() if len(_shape(v)) == 2)
    return AnimaFileInfo(prefix, cfg, weights.most_common(1)[0][0] if weights else "unknown", formats, ignored)


def inspect_file(path: str | Path) -> AnimaFileInfo:
    from graft_core.loading.state_dict import read_header

    header, _meta = read_header(path)
    return inspect_header(header)
