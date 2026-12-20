"""LoRA targets of the LTX-2.5 transformer (`FamilySpec.lora`): every live module under its own (diffusers) name and under the
reference name the LTX-2 trainers write (`diffusion_model.transformer_blocks.0.attn1.to_q`; the attention and feed-forward
names are the same in both; `patchify_proj` / `adaln_single` / `q_norm` and the connectors' `transformer_1d_blocks` differ and
are added under their reference names too). Prefixes `diffusion_model.`, `transformer.` and kohya `lora_unet_` are the key
parser's. IC-LoRA metadata (`reference_downscale_factor`) is read by the side-input reader below and given to the network call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graft_core.toolkit.lora import register_lora_inputs, side_inputs
from graft_core.toolkit import lora as t


def _shapes(base: Path) -> dict[str, tuple[int, ...]]:
    from graft_ltx.dit.network import build, inspect_transformer

    info = inspect_transformer(base)
    return t.weight_shapes(build(info.config, info.connector))


def model_index(base: Path) -> t.ComponentIndex:
    def make() -> t.ComponentIndex:
        from graft_core.toolkit.weights import read_header, strip_prefixes

        from graft_ltx.dit.network import PREFIXES, rename

        shapes = _shapes(base)
        index = t.direct_index("transformer", shapes)
        header, _ = read_header(base)
        for key in strip_prefixes(header, PREFIXES):
            if not key.endswith(".weight"):
                continue
            ref, name = key[: -len(".weight")], (rename(key) or key)[: -len(".weight")]
            if ref != name and name in shapes:
                index.add((ref,), t.Source(shapes[name][0], [t.Target("transformer", name, shapes[name])]))
        return index

    return t.cached_index("ltx2", base, make)


def lora(arch: str, base: Path | None) -> dict[str, Any]:
    return {} if base is None else {"model": model_index(Path(base))}


def _ic_reader(metadata: Any, keys: Any) -> dict[str, Any] | None:
    raw = metadata.get("reference_downscale_factor") if hasattr(metadata, "get") else None
    if raw is None:
        return None
    try:
        return {"reference_downscale_factor": max(1, int(float(raw)))}
    except (TypeError, ValueError):
        return None


def reference_scale(descriptor: Any) -> int | None:
    """How much smaller than the clip the model's last IC-LoRA wants its control video (None: no LoRA records it)."""
    scales = [int(s["reference_downscale_factor"]) for s in side_inputs(descriptor or {}) if s.get("reference_downscale_factor")]
    return scales[-1] if scales else None


register_lora_inputs("ltx2", _ic_reader)
