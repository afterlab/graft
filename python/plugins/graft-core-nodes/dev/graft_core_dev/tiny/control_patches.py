"""Tiny control patches (Fun ControlNet Union, ControlNet-LLLite) for the families' harnesses: `chain(name, ...)` writes one that fits the
harness' network and gives its plain chain with the control applied."""

from __future__ import annotations

import re
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

CHAINS = {"zimage": "cfg", "qwen_image": "base", "qwen_image21": "base_cfg", "flux2": "dev", "h3": "t2va", "anima": "base"}  # harness -> its chain


def _module(name: str, fam: ModuleType, channels: int) -> torch.nn.Module:
    from graft_core.patches import fun_union as f, lllite

    if name == "zimage":
        from graft_core.families.zimage.config import ZImageConfig

        return f._zimage_module(ZImageConfig(dim=fam.DIM, heads=fam.HEADS, ffn=fam.FFN, adaln=fam.DIM), 4 * (2 * channels + 1), 2, 1)
    if name == "qwen_image":
        heads, head = fam._TINY["num_attention_heads"], fam._TINY["attention_head_dim"]
        return f._qwen_module(heads * head, heads, head, 4 * (2 * channels + 1), 2)
    if name == "qwen_image21":
        from graft_core.families.qwen_image21.network import NetConfig

        return f._qwen21_module(NetConfig(**fam._TINY), 2 * channels + 1, 2)
    if name == "flux2":
        return f._flux2_module(128, 1, 128, 3.0, 2 * channels + 4, 1)
    if name == "h3":
        return f._h3_module(fam.tiny_config(), 100, 2)
    cfg = fam.tiny_config()
    dims = {"self_attn_q_proj": cfg.dim, "cross_attn_q_proj": cfg.dim, "mlp_layer1": cfg.dim}
    return lllite.AnimaLLLite([f"lllite_dit_blocks_{i}_{t}" for i in range(cfg.layers) for t in dims], 3, 32, 16, 8, 1, None,
                              {f"lllite_dit_blocks_{i}_{t}": d for i in range(cfg.layers) for t, d in dims.items()})


def _file_names(name: str, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The network's names as the releases write them (the loaders' conversions, backwards)."""
    out = {}
    for key, value in state.items():
        key = re.sub(r"^(control_\w+?)_before\.", r"\1.0.before_proj.", key)
        key = re.sub(r"^(control_\w+?)_after\.(\d+)\.", r"\1.\2.after_proj.", key)
        if name == "anima":
            key = re.sub(r"^lllite\.", "", re.sub(r"^conditioning1\.", "lllite_conditioning1.", key))
        if name == "zimage":
            key = key.replace(".attention.out.", ".attention.to_out.0.").replace(".q_norm.", ".norm_q.").replace(".k_norm.", ".norm_k.")
            if key.endswith(".attention.qkv.weight"):
                out |= {key.replace("qkv", f"to_{p}"): v.clone() for p, v in zip("qkv", value.chunk(3))}
                continue
        out[key] = value
    return out


def chain(name: str, fam: ModuleType, steps: list[dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    """`steps` (the harness' chain `CHAINS[name]`) with a tiny control patch on both sides of the sampler."""
    from PIL import Image

    from graft_core_dev.tiny.writers import write_safetensors

    torch.manual_seed(5)
    module = _module(name, fam, {"flux2": 128, "qwen_image21": 64}.get(name, 16))
    state = {k: v.detach() if v.ndim < 2 else torch.randn_like(v) * 0.05 for k, v in module.state_dict().items() if "inv_freq" not in k}
    file = write_safetensors(root / f"tiny-{name}-control.safetensors", _file_names(name, state), dtype=torch.float32 if name == "h3" else torch.bfloat16)
    picture = root / "control.png"
    Image.effect_mandelbrot((fam.SIZE, fam.SIZE), (-2, -1.5, 1, 1.5), 50).convert("RGB").save(picture)
    at = next(i for i, s in enumerate(steps) if s["node"] == "Sampler")
    sample = {**steps[at], "inputs": dict(steps[at]["inputs"])}
    sides = [s for s in ("positive", "negative") if s in sample["inputs"]]
    control = {"id": "control", "node": "ApplyControlPatch", "inputs": {
        "patch": {"path": str(file), "name": file.name, "kind": "model_patch"}, "image": {"$from": "map.image"}, "strength": 0.8,
        "vae": {"$from": "vae.vae"}, **{s: sample["inputs"][s] for s in sides}}}
    sample["inputs"] |= {s: {"$from": f"control.{s}"} for s in sides}
    before = [s for s in steps[:at] if s["id"] != "vae"]
    vae = [s for s in steps if s["id"] == "vae"]
    return [*before, *vae, {"id": "map", "node": "LoadImage", "inputs": {"file": {"path": str(picture)}}}, control, sample]
