"""Anima ControlNet-LLLite (kohya-ss/sd-scripts `networks/control_net_lllite_anima.py`, Apache-2.0; SOURCE.md): a small
conditioning trunk turns the control image into one embedding per DiT token, and a tiny MLP per target linear of every
block (self-attention q / k / v, cross-attention q, the MLP's first layer) adds a correction to that linear's input:
`linear(x + up(silu(film(mid([cond + depth_embed, silu(down(x))])))) * strength)`.

Files of the v2 layout (`lllite.version` 2: FiLM, per-module depth embeddings, optional ASPP) with 3 input channels;
the 4-channel inpainting releases are refused (Graft has no inpainting). The control image is read at the latent's
pixel size in -1..1 (the trunk's two stride-4 convolutions land on the 2x2-patch token grid). The corrections are
forward pre-hooks on the live network's linears, added in `install()` and removed in `restore()`; the trunk runs
once per run and the per-call strengths come from the run (rows without the control get none).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from torch import nn

from graft_core import patches
from graft_core.patches.control import ControlKind, register_control

COND = "lllite_conditioning1."
TARGET = re.compile(r"^lllite_dit_blocks_(\d+)_(self_attn_q_proj|self_attn_k_proj|self_attn_v_proj|cross_attn_q_proj|mlp_layer1)$")
PATHS = {"self_attn_q_proj": "self_attn.q_proj", "self_attn_k_proj": "self_attn.k_proj", "self_attn_v_proj": "self_attn.v_proj",
         "cross_attn_q_proj": "cross_attn.q_proj", "mlp_layer1": "mlp.layer1"}
ASPP_DILATIONS = (1, 2, 4, 8)


def _gn(ch: int) -> nn.GroupNorm:
    groups = 8
    while groups > 1 and ch % groups:
        groups //= 2
    return nn.GroupNorm(groups, ch)


class _ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.norm1, self.conv1 = _gn(ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2, self.conv2 = _gn(ch), nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))


class _ASPP(nn.Module):
    def __init__(self, ch: int, dilations: tuple[int, ...]):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Conv2d(ch, ch, 1) if d == 1 else nn.Conv2d(ch, ch, 3, padding=d, dilation=d), _gn(ch), nn.SiLU())
            for d in dilations)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_conv = nn.Sequential(nn.Conv2d(ch, ch, 1), _gn(ch), nn.SiLU())
        self.proj = nn.Sequential(nn.Conv2d(ch * (len(dilations) + 1), ch, 1), _gn(ch), nn.SiLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [b(x) for b in self.branches]
        outs.append(F.interpolate(self.global_conv(self.global_pool(x)), size=x.shape[-2:], mode="bilinear", align_corners=False))
        return self.proj(torch.cat(outs, dim=1))


class Conditioning(nn.Module):
    """Control image [B, C, 16h, 16w] -> [B, h * w, cond_emb_dim] (row-major tokens)."""

    def __init__(self, in_ch: int, cond_dim: int, emb_dim: int, resblocks: int, aspp: tuple[int, ...] | None):
        super().__init__()
        half = cond_dim // 2
        self.conv1, self.norm1 = nn.Conv2d(in_ch, half, 4, stride=4), _gn(half)
        self.conv2, self.norm2 = nn.Conv2d(half, half, 3, padding=1), _gn(half)
        self.conv3, self.norm3 = nn.Conv2d(half, cond_dim, 4, stride=4), _gn(cond_dim)
        self.resblocks = nn.ModuleList(_ResBlock(cond_dim) for _ in range(resblocks))
        self.aspp = _ASPP(cond_dim, aspp) if aspp else None
        self.proj = nn.Conv2d(cond_dim, emb_dim, 1)
        self.out_norm = nn.LayerNorm(emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = F.silu(self.norm2(self.conv2(h)))
        h = F.silu(self.norm3(self.conv3(h)))
        for block in self.resblocks:
            h = block(h)
        if self.aspp is not None:
            h = self.aspp(h)
        h = self.proj(h)
        return self.out_norm(h.flatten(2).transpose(1, 2))


class Module(nn.Module):
    """The correction of one target linear's input."""

    def __init__(self, in_dim: int, emb_dim: int, mlp_dim: int):
        super().__init__()
        self.down = nn.Linear(in_dim, mlp_dim)
        self.mid = nn.Linear(mlp_dim + emb_dim, mlp_dim)
        self.cond_to_film = nn.Linear(emb_dim, 2 * mlp_dim)
        self.up = nn.Linear(mlp_dim, in_dim)
        self.depth_embed = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        local = cond + self.depth_embed
        h = F.silu(self.down(x))
        gamma, beta = self.cond_to_film(local).chunk(2, dim=-1)
        m = F.silu(self.mid(torch.cat([local, h], dim=-1)) * (1 + gamma) + beta)
        return self.up(m)


class AnimaLLLite(nn.Module):
    def __init__(self, names: list[str], in_ch: int, cond_dim: int, emb_dim: int, mlp_dim: int, resblocks: int,
                 aspp: tuple[int, ...] | None, dims: dict[str, int]):
        super().__init__()
        self.conditioning1 = Conditioning(in_ch, cond_dim, emb_dim, resblocks, aspp)
        self.lllite = nn.ModuleDict({n: Module(dims[n], emb_dim, mlp_dim) for n in names})


def _names(keys: list[str]) -> list[str]:
    return sorted({k.split(".", 1)[0] for k in keys if TARGET.match(k.split(".", 1)[0])},
                  key=lambda n: (int(TARGET.match(n).group(1)), n))


def _detect(keys: list[str], meta: dict[str, Any]) -> bool:
    return any(k.startswith(COND) for k in keys) and bool(_names(keys))


def _check(keys: list[str], meta: dict[str, Any]) -> None:
    version = str((meta or {}).get("lllite.version", "2"))
    if version != "2":
        raise g.Unsupported(f"Anima ControlNet-LLLite version {version} is not supported (v2 files only)")
    if not any(k.endswith(".cond_to_film.weight") for k in keys):
        raise g.Unsupported("this LLLite file has no FiLM layers (the v1 layout); only v2 Anima LLLite files are supported")


def _load(path: Path) -> nn.Module:
    from graft_core.loading.meta import empty_module
    from graft_core.loading.state_dict import read_header

    header, meta = read_header(path)
    shapes = {k: tuple(v.shape) for k, v in header.items()}
    _check(list(shapes), meta or {})
    in_ch = int(shapes[COND + "conv1.weight"][1])
    if in_ch != 3:
        raise g.Unsupported(f"{path.name}: a {in_ch}-channel LLLite (the inpainting release) is not supported; Graft has no inpainting")
    names = _names(list(shapes))
    aspp = None
    if any(k.startswith(COND + "aspp.") for k in shapes):
        n = len({k.split(".")[3] for k in shapes if k.startswith(COND + "aspp.branches.")})
        dil = tuple(int(x) for x in str((meta or {}).get("lllite.aspp_dilations", "")).replace(" ", "").split(",") if x)
        aspp = dil if len(dil) == n else ASPP_DILATIONS[:n]
    first = names[0]
    module = empty_module(lambda: AnimaLLLite(
        names, in_ch, cond_dim=int(shapes[COND + "conv3.weight"][0]), emb_dim=int(shapes[COND + "proj.weight"][0]),
        mlp_dim=int(shapes[f"{first}.down.weight"][0]), resblocks=len({k.split(".")[2] for k in shapes if k.startswith(COND + "resblocks.")}),
        aspp=aspp, dims={n: int(shapes[f"{n}.down.weight"][1]) for n in names}))
    from safetensors.torch import load_file

    raw = load_file(str(path))
    state = {}
    for key, value in raw.items():
        state["conditioning1." + key[len(COND):] if key.startswith(COND) else "lllite." + key] = value
    missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise g.ModelLoadError(f"{path.name}: LLLite keys do not fit (missing {missing[:4]}, unexpected {unexpected[:4]})")
    return module


class AnimaControl:
    def __init__(self, module: nn.Module, run: Any, i: int):
        self.m, self.run, self.c = module, run, run.controls[i]
        self.cond: torch.Tensor | None = None
        self.trunk: dict[tuple, torch.Tensor] = {}

    def install(self) -> list[Any]:
        net = self.run.info.network
        handles = []
        for name in self.m.lllite:
            block, part = TARGET.match(name).groups()
            target = net.blocks[int(block)].get_submodule(PATHS[part])
            handles.append(target.register_forward_pre_hook(self._hook(self.m.lllite[name])).remove)
        return [*handles, patches.attach("anima.pre_blocks", self._pre), self.trunk.clear]

    def _pre(self, hidden: torch.Tensor, ctx: Any) -> torch.Tensor:
        self.cond = None
        scales = self.c.scales
        if scales is None:
            return hidden
        nb, tokens = hidden.shape[0], hidden.shape[1]
        dt = self.m.conditioning1.conv1.weight.dtype
        key = (hidden.device, dt)
        if key not in self.trunk:
            self.trunk[key] = self.m.conditioning1(self.c.hint.to(hidden.device, dt))
            self.c.forwards += 1
        cond = self.trunk[key]
        if cond.shape[1] != tokens:
            raise g.ModelLoadError(f"Anima LLLite: the control map gives {cond.shape[1]} tokens, the latent has {tokens} "
                                   "(single images only; the map is read at the latent's pixel size)")
        reps = nb // cond.shape[0] if cond.shape[0] != nb else 1
        self.cond = cond.repeat(reps, 1, 1) if reps > 1 else cond
        self.scales = scales.to(hidden.device, torch.float32).reshape(-1, 1, 1)
        return hidden

    def _hook(self, module: nn.Module):
        def hook(_linear: nn.Module, args: tuple) -> tuple | None:
            if self.cond is None:
                return None
            x = args[0]
            out = module(x.to(self.cond.dtype), self.cond)
            return (x + (out * self.scales).to(x.dtype), *args[1:])

        return hook


g.model_rule("model_patch", arch="anima", tensors=[{"name": COND + "conv1.weight", "shape": [-1, -1, 4, 4]},
                                                {"name": COND + "proj.weight"}, {"name": "lllite_dit_blocks_*"}],
             description="Anima ControlNet-LLLite")

register_control(ControlKind("lllite_anima", "Anima ControlNet-LLLite", ("anima",), _detect, _load, "pixels", AnimaControl, _check))
