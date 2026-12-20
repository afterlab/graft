"""Deep shrink and HyperTile for SD UNets (diffusers `UNet2DConditionModel`: SD 1.x, SDXL), as model hooks.

Deep shrink (kohya's "Deep shrink" high-resolution fix; written from its description): while the sigma is inside a
window at the start of the run, the features after one input block (`block`, counted as the UNet's skip outputs: 0 is
conv_in, then every resnet / attention pair and every downsampler in order, the LDM `input_blocks` numbering) are
downscaled by `factor`, so the deeper blocks see the native-size layout and compose one subject instead of repeating it.
`after_skip` keeps that block's own skip output at full size (only what the next block reads is shrunk). On the way up,
an up block whose input and skip outputs differ in size gets them resized to its largest skip output (`upscale_method`),
and the last features to the latent's size, so the run ends at the full size; outside the window nothing is resized.

HyperTile (tfernd/HyperTile, MIT; written from its description): the self-attention (`attn1`) of the transformer blocks
at the top `max_depth + 1` UNet levels runs on tiles of about `tile_size` pixels instead of the whole picture: the
tokens [B, h*w, C] are cut into nh x nw tiles, attention runs per tile, the tiles are put back. nh and nw are picked from
the divisors of h and w that leave tiles of at least the tile size (among the `swap_size` smallest such tiles, by a
seeded random choice per call). Cross-attention is unchanged.
"""

from __future__ import annotations

import math
import random
from typing import Any

import graft as g
import torch
import torch.nn.functional as F

from graft_core.sampling import extensions

SHRINK, TILE = "deep_shrink", "hypertile"
DOWN_METHODS = ("bicubic", "bilinear", "area", "nearest-exact")
UP_METHODS = ("bicubic", "bilinear", "nearest-exact")


def find_unet(network: torch.nn.Module, what: str) -> torch.nn.Module:
    for module in network.modules():
        if type(module).__name__ == "UNet2DConditionModel":
            return module
    raise g.UserError(f"{what} works on SD UNets (SD 1.5, SDXL); this network has none")


def resize(x: torch.Tensor, size: tuple[int, int], method: str) -> torch.Tensor:
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    corners = {"align_corners": False} if method in ("bilinear", "bicubic") else {}
    return F.interpolate(x, size=tuple(size), mode=method, **corners)


def _first(args: tuple, kwargs: dict, key: str = "hidden_states") -> tuple[tuple, dict, torch.Tensor | None]:
    if args:
        return args, kwargs, args[0]
    return args, kwargs, kwargs.get(key)


def _replace(args: tuple, kwargs: dict, value: torch.Tensor, key: str = "hidden_states") -> tuple[tuple, dict]:
    if args:
        return (value, *args[1:]), kwargs
    return args, {**kwargs, key: value}


def skip_sites(unet: torch.nn.Module) -> list[tuple[torch.nn.Module, torch.nn.Module]]:
    """Per skip output (LDM input-block index): (producer, the module that reads it next)."""
    producers: list[torch.nn.Module] = [unet.conv_in]
    for block in unet.down_blocks:
        attns = getattr(block, "attentions", None)
        for k, resnet in enumerate(block.resnets):
            producers.append(attns[k] if attns is not None and len(attns) > k else resnet)
        for down in getattr(block, "downsamplers", None) or []:
            producers.append(down)
    readers: list[torch.nn.Module] = []
    for j, block in enumerate(unet.down_blocks):
        if not readers:
            readers.append(block)  # conv_in -> down block 0
        for k in range(1, len(block.resnets)):
            readers.append(block.resnets[k])
        nxt = unet.down_blocks[j + 1] if j + 1 < len(unet.down_blocks) else unet.mid_block
        downs = getattr(block, "downsamplers", None) or []
        if downs:
            readers.append(downs[0])
        readers.append(nxt)
    return list(zip(producers, readers, strict=True))


class DeepShrinkHook:
    def __init__(self, info, params: dict):
        self.info = info
        self.block = int(params.get("block", 3))
        self.factor = float(params.get("factor", 2.0))
        self.after_skip = bool(params.get("after_skip", True))
        self.down = str(params.get("downscale_method", "bicubic"))
        self.up = str(params.get("upscale_method", "bicubic"))
        if self.down not in DOWN_METHODS or self.up not in UP_METHODS:
            raise g.UserError(f"Deep shrink methods: downscale one of {list(DOWN_METHODS)}, upscale one of {list(UP_METHODS)}")
        self.top = float(info.ms.percent_to_sigma(float(params.get("start", 0.0))))
        self.bottom = float(info.ms.percent_to_sigma(float(params.get("end", 0.35))))
        self.active = self.shrunk = False
        self.size: tuple[int, int] | None = None
        self.handles: list[Any] = []

    def idle(self) -> str | None:
        return None if self.shrunk else "no step of this run lies between its start and end. Make the window wider, or use more steps."

    def _shrink(self, x: torch.Tensor) -> torch.Tensor:
        self.shrunk = True
        h, w = x.shape[-2:]
        return resize(x, (max(1, round(h / self.factor)), max(1, round(w / self.factor))), self.down)

    def install(self) -> None:
        unet = find_unet(self.info.network, "Deep shrink")
        sites = skip_sites(unet)
        if not 0 <= self.block < len(sites):
            raise g.UserError(f"Deep shrink: block must be 0..{len(sites) - 1} for this UNet, got {self.block}")
        producer, reader = sites[self.block]
        if self.after_skip:
            def pre(_m, args, kwargs):
                args, kwargs, x = _first(args, kwargs)
                return _replace(args, kwargs, self._shrink(x)) if self.active and x is not None else (args, kwargs)
            self.handles.append(reader.register_forward_pre_hook(pre, with_kwargs=True))
        else:
            def post(_m, _args, out):
                if not self.active:
                    return out
                if isinstance(out, torch.Tensor):
                    return self._shrink(out)
                return (self._shrink(out[0]), *out[1:])
            self.handles.append(producer.register_forward_hook(post))

        def up_pre(_m, args, kwargs):
            res = kwargs.get("res_hidden_states_tuple")
            hidden = kwargs.get("hidden_states")
            if hidden is None or not res:
                return args, kwargs
            size = max((tuple(r.shape[-2:]) for r in res), key=lambda s: s[0] * s[1])
            if all(tuple(r.shape[-2:]) == size for r in res) and tuple(hidden.shape[-2:]) == size:
                return args, kwargs
            return args, {**kwargs, "hidden_states": resize(hidden, size, self.up),
                          "res_hidden_states_tuple": tuple(resize(r, size, self.up) for r in res)}

        for block in unet.up_blocks:
            self.handles.append(block.register_forward_pre_hook(up_pre, with_kwargs=True))

        def size_in(_m, args, kwargs):  # the call's latent size, for the last resize (block 0 shrunk before its skip)
            _a, _k, x = _first(args, kwargs, "sample")
            self.size = tuple(x.shape[-2:]) if x is not None else None

        def size_out(_m, args):
            x = args[0]
            if self.size is not None and tuple(x.shape[-2:]) != self.size:
                return (resize(x, self.size, self.up), *args[1:])
            return None

        self.handles.append(unet.register_forward_pre_hook(size_in, with_kwargs=True))
        self.handles.append(unet.conv_out.register_forward_pre_hook(size_out))
        self.info.ctx.log.info("Deep shrink: block %d by %g for sigma %.4g .. %.4g (%s skip)", self.block, self.factor, self.top,
                               self.bottom, "after" if self.after_skip else "before")

    def restore(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.active = False

    def model_call(self, call, x_in, t, sigma, rows, extra):
        s = float(torch.as_tensor(sigma).flatten()[0])
        self.active = self.bottom <= s <= self.top
        try:
            return call(x_in, t, sigma, rows, extra)
        finally:
            self.active = False


def random_divisor(value: int, min_value: int, options: int, rng: random.Random) -> int:
    """The number of tiles along a side of `value` cells: one of the `options` largest counts n (n divides value) whose
    tiles are at least `min_value` cells."""
    min_value = max(1, min(min_value, value))
    sizes = [i for i in range(min_value, value + 1) if value % i == 0]
    counts = [value // i for i in sizes[: max(1, options)]]
    return counts[rng.randrange(len(counts))] if len(counts) > 1 else counts[0]


def level_sizes(h: int, w: int, depth: int) -> list[tuple[int, int]]:
    """(h, w) of the UNet levels 0..depth (each downsampler: ceil of a half)."""
    out = [(h, w)]
    for _ in range(depth):
        h, w = math.ceil(h / 2), math.ceil(w / 2)
        out.append((h, w))
    return out


class HyperTileHook:
    def __init__(self, info, params: dict):
        self.info = info
        self.tile = max(32, int(params.get("tile_size", 256))) // 8
        self.swap = int(params.get("swap_size", 2))
        self.depth = int(params.get("max_depth", 1))
        self.scale_depth = bool(params.get("scale_depth", False))
        self.rng = random.Random(int(params.get("seed", 0)))
        h, w = int(info.latent_shape[-2]), int(info.latent_shape[-1])
        self.levels = {a * b: (i, a, b) for i, (a, b) in reversed(list(enumerate(level_sizes(h, w, self.depth))))}
        self.handles: list[Any] = []
        self.tiled = 0

    def plan(self, n: int) -> tuple[int, int, int, int] | None:
        level = self.levels.get(n)
        if level is None:
            return None
        i, h, w = level
        side = max(1, self.tile // (2 ** i)) if self.scale_depth else self.tile
        nh, nw = random_divisor(h, side, self.swap, self.rng), random_divisor(w, side, self.swap, self.rng)
        return (nh, nw, h, w) if nh * nw > 1 else None

    def idle(self) -> str | None:
        return None if self.tiled else "the picture is too small to be cut into tiles of this size. Make the tiles smaller, or take it out."

    def install(self) -> None:
        unet = find_unet(self.info.network, "HyperTile")
        sites = [m for name, m in unet.named_modules() if name.endswith(".attn1")]

        def pre(module, args, kwargs):
            args, kwargs, x = _first(args, kwargs)
            module._graft_tile = None
            if x is None or x.ndim != 3 or kwargs.get("encoder_hidden_states") is not None or kwargs.get("attention_mask") is not None:
                return args, kwargs
            plan = self.plan(int(x.shape[1]))
            if plan is None:
                return args, kwargs
            nh, nw, h, w = plan
            b, _, c = x.shape
            tiles = x.view(b, nh, h // nh, nw, w // nw, c).permute(0, 1, 3, 2, 4, 5).reshape(b * nh * nw, (h // nh) * (w // nw), c)
            module._graft_tile = plan
            self.tiled += 1
            return _replace(args, kwargs, tiles)

        def post(module, _args, out):
            plan = getattr(module, "_graft_tile", None)
            if plan is None:
                return out
            module._graft_tile = None
            nh, nw, h, w = plan
            c = out.shape[-1]
            b = out.shape[0] // (nh * nw)
            return out.view(b, nh, nw, h // nh, w // nw, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h * w, c)

        for m in sites:
            self.handles.append(m.register_forward_pre_hook(pre, with_kwargs=True))
            self.handles.append(m.register_forward_hook(post))
        self.info.ctx.log.info("HyperTile: tiles of %d latent cells on %d self-attention layer(s), levels 0..%d", self.tile,
                               len(sites), self.depth)

    def restore(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        for _name, m in find_unet(self.info.network, "HyperTile").named_modules():
            if hasattr(m, "_graft_tile"):
                del m._graft_tile


extensions.register_hook(SHRINK, lambda info, params: DeepShrinkHook(info, params), title="Deep shrink (SD 1.x, SDXL)")
extensions.register_hook(TILE, lambda info, params: HyperTileHook(info, params), title="HyperTile (SD 1.x, SDXL)")

__all__ = ["SHRINK", "TILE", "DeepShrinkHook", "HyperTileHook", "random_divisor", "skip_sites"]
