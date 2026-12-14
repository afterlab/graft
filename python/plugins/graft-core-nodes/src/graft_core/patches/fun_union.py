"""Fun ControlNet Union patches (alibaba-pai, VideoX-Fun, Apache-2.0; SOURCE.md): a parallel chain of control
transformer blocks over the VAE-encoded control image whose zero-initialised skips are added to the base network's
blocks, for Z-Image (Turbo / Base, the 2.1 and 2.1 lite releases), Qwen-Image (20B / 2512) and Qwen-Image 2.1.

Written from VideoX-Fun `videox_fun/models/{z_image,qwenimage,qwenimage21}_transformer2d_control.py` and the control
pipelines: the control context is [control latent, inpaint mask, masked-image latent] on the channel axis, packed like
the latent (Z-Image 2x2 patches, channel fastest; Qwen-Image 2x2 tokens, channel-major; Qwen-Image 2.1 unpatched). Graft
exposes the control modes only (no inpainting): the mask channel is 0 and the masked-image latent zeros, as in the
reference's control-only call. The first control block adds `before_proj(control)` to the base stream; every control
block returns `after_proj(c)` as the skip of its base layer (the releases' layer lists: evenly spaced from 0, see
`control.places`); the base output there becomes `hidden + skip * strength`. The projections are held outside the
block modules (`<stack>_before`, `<stack>_after.<j>`; the files' `<stack>.<j>.before_proj` / `after_proj` keys are
renamed at load): they run outside the blocks' forward calls, so under sequential offload they belong to the part of the
patch that stays on the accelerator, not to the streamed blocks.

The control blocks are the family's own block classes (the same attention call site, norms and modulation), run
through the network's own block call (`patches.run_blocks` point `<loop>.pre`), so masks, RoPE, modulation rows and
the Qwen-Image 2.1 prefix KV cache (a cache of its own for the control stream) are exactly the base network's. The
family networks are never edited (seam SM2): the patches attach at their declared points.
"""

from __future__ import annotations

import dataclasses
import functools
import re
from pathlib import Path
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core import patches
from graft_core.patches.control import ControlKind, places, register_control

PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")


def _strip(keys: list[str]) -> tuple[str, list[str]]:
    for p in PREFIXES:
        if keys and all(k.startswith(p) for k in keys):
            return p, [k[len(p):] for k in keys]
    return "", list(keys)


def _count(keys: list[str], prefix: str) -> int:
    return len({k[len(prefix):].split(".", 1)[0] for k in keys if k.startswith(prefix)})


def _shapes(path: Path) -> dict[str, tuple[int, ...]]:
    from graft_core.loading.state_dict import read_header

    header, _meta = read_header(path)
    return {k: tuple(v.shape) for k, v in header.items()}


_PROJ = re.compile(r"^(control_blocks|control_layers|control_noise_refiner)\.(\d+)\.(before_proj|after_proj)\.(.+)$")


def _projections(state: dict[str, Any]) -> dict[str, Any]:
    """`<stack>.<j>.before_proj.*` -> `<stack>_before.*` (block 0 only) and `<stack>.<j>.after_proj.*` ->
    `<stack>_after.<j>.*` (module docstring)."""
    out: dict[str, Any] = {}
    for key, value in state.items():
        m = _PROJ.match(key)
        if m is None:
            out[key] = value
            continue
        stack, j, proj, tail = m.groups()
        if proj == "before_proj" and j != "0":
            raise g.ModelLoadError(f"Fun ControlNet: unexpected {key} (only the first control block has before_proj)")
        out[f"{stack}_before.{tail}" if proj == "before_proj" else f"{stack}_after.{j}.{tail}"] = value
    return out


def _proj_modules(module: nn.Module, stack: str, dim: int, count: int) -> None:
    """The projections of one control stack (a ModuleDict, so weight streaming never treats them as blocks)."""
    setattr(module, f"{stack}_before", nn.Linear(dim, dim))
    setattr(module, f"{stack}_after", nn.ModuleDict({str(j): nn.Linear(dim, dim) for j in range(count)}))


def _load(path: Path, factory, convert=None) -> nn.Module:
    """Build on meta, read the file through the quant interface (bf16 stays bf16; int8 / ConvRot int8 and the other
    Q1 formats stay quantised), convert the keys, assign strictly."""
    from graft_core.components.quant import load_quantized, read_quant_state
    from graft_core.loading.meta import empty_module

    keys = list(_shapes(path))
    prefix, _ = _strip(keys)
    state = read_quant_state(path)
    state = {k[len(prefix):]: v for k, v in state.items()}
    if convert is not None:
        state = convert(state)
    state = _projections(state)
    module = empty_module(factory)
    load_quantized(module, state, device="cpu", compute_dtype=torch.bfloat16)
    return module


def _same_scale(scales: torch.Tensor) -> float | None:
    s = scales.reshape(-1)
    return float(s[0]) if bool((s == s[0]).all()) else None


def _add(hidden: torch.Tensor, hint: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """`hidden + hint * strength` (the reference's arithmetic when every row has the same strength)."""
    one = _same_scale(scales)
    if one is not None:
        return hidden + (hint * one).to(hidden.dtype)
    return hidden + (hint * scales.to(hint.device, torch.float32).reshape(-1, *[1] * (hint.dim() - 1))).to(hidden.dtype)


def _context(latent: torch.Tensor, in_ch: int, what: str) -> torch.Tensor:
    """[control latent, mask 0, masked-image latent 0] for a control-only call (or the latent alone for releases
    trained without the inpaint channels)."""
    c = latent.shape[1]
    if in_ch == c:
        return latent
    if in_ch == 2 * c + 1:
        z = latent.new_zeros((latent.shape[0], 1, *latent.shape[2:]))
        return torch.cat([latent, z, torch.zeros_like(latent)], dim=1)
    raise g.ModelLoadError(f"{what}: the patch reads {in_ch} control channels, the model's latent has {c}")


class _Controller:
    """Shared per-run bookkeeping: the control (its prepared hint and this call's strengths) and the skips of the
    current network call."""

    point_base = ""

    def __init__(self, module: nn.Module, run: Any, i: int):
        self.m, self.run, self.c = module, run, run.controls[i]
        self.state: dict[str, Any] = {}

    def _hint(self, nb: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.c.rows_hint(nb, device, dtype)

    def _skip(self, name: str, j: int, hidden: Any, _ctx: Any) -> Any:
        hints = self.state.get(name)
        if not hints:
            return hidden
        if isinstance(hidden, tuple):
            return (hidden[0], _add(hidden[1], hints[j], self.state["scales"]))
        return _add(hidden, hints[j], self.state["scales"])

    def _attach(self, points: dict[str, Any]) -> list[Any]:
        return [patches.attach(name, fn) for name, fn in points.items()]


# --- Z-Image ---------------------------------------------------------------------------------------------------------


def _zimage_config(shapes: dict[str, tuple[int, ...]]):
    from graft_core.families.zimage.config import ZImageConfig

    dim = int(shapes["control_layers.0.after_proj.weight"][0])
    head = int(shapes["control_layers.0.attention.norm_q.weight"][0])
    return ZImageConfig(dim=dim, heads=dim // head, ffn=int(shapes["control_layers.0.feed_forward.w1.weight"][0]),
                        adaln=int(shapes["control_layers.0.adaLN_modulation.0.weight"][1]))


def _zimage_module(cfg, in_features: int, layers: int, refiners: int) -> nn.Module:
    from graft_core.families.zimage.network import Block

    class ZImageFunUnion(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg, self.in_features = cfg, in_features
            self.control_all_x_embedder = nn.ModuleDict({f"{cfg.patch}-1": nn.Linear(in_features, cfg.dim, bias=True)})
            self.control_layers = nn.ModuleList([Block(cfg, modulation=True) for _ in range(layers)])
            self.control_noise_refiner = nn.ModuleList([Block(cfg, modulation=True) for _ in range(refiners)])
            _proj_modules(self, "control_layers", cfg.dim, layers)
            _proj_modules(self, "control_noise_refiner", cfg.dim, refiners)

    return ZImageFunUnion()


def _zimage_convert(state: dict[str, Any]) -> dict[str, Any]:
    """VideoX-Fun's diffusers names -> the Z-Image network's single-file names (fused qkv)."""
    out: dict[str, Any] = {}
    fused: dict[str, dict[str, Any]] = {}
    for key, value in state.items():
        head, sep, tail = key.partition(".attention.")
        if sep and tail in ("to_q.weight", "to_k.weight", "to_v.weight"):
            fused.setdefault(head, {})[tail[3]] = value
            continue
        key = key.replace(".attention.to_out.0.", ".attention.out.").replace(".attention.norm_q.", ".attention.q_norm.")
        out[key.replace(".attention.norm_k.", ".attention.k_norm.")] = value
    for head, parts in fused.items():
        if any(type(parts.get(p)) is not torch.Tensor for p in "qkv"):
            raise g.Unsupported("a quantised Z-Image Fun ControlNet file cannot be fused into the network's qkv; use the bf16 release")
        out[f"{head}.attention.qkv.weight"] = torch.cat([parts["q"], parts["k"], parts["v"]], dim=0)
    return out


def _zimage_detect(keys: list[str], _meta: dict[str, Any]) -> bool:
    _, keys = _strip(keys)
    return any(k.startswith("control_all_x_embedder.") for k in keys) and any(k.startswith("control_layers.") for k in keys)


def _zimage_check(keys: list[str], _meta: dict[str, Any]) -> None:
    _, keys = _strip(keys)
    if "control_noise_refiner.0.before_proj.weight" not in keys:
        raise g.Unsupported("this Z-Image Fun ControlNet release (1.0 / 2.0 layout, no control noise refiner) is not supported; "
                            "use Z-Image Turbo Fun ControlNet Union 2.1 or 2.1 lite")


def _zimage_load(path: Path) -> nn.Module:
    shapes = _shapes(path)
    prefix, _ = _strip(list(shapes))
    shapes = {k[len(prefix):]: v for k, v in shapes.items()}
    _zimage_check(list(shapes), {})
    cfg = _zimage_config(shapes)
    embed = next(k for k in shapes if k.startswith("control_all_x_embedder.") and k.endswith(".weight"))
    module = _load(path, lambda: _zimage_module(cfg, int(shapes[embed][1]), _count(list(shapes), "control_layers."),
                                                _count(list(shapes), "control_noise_refiner.")), _zimage_convert)
    # Releases trained without the reference's add_control_noise_refiner_correctly flag ship an untrained (all-zero)
    # control noise refiner: the reference then runs the main control layers over the refiner stage instead.
    after = getattr(module.control_noise_refiner_after["0"], "weight", None)
    module.refiner_from_layers = isinstance(after, torch.Tensor) and not bool(torch.count_nonzero(after))
    return module


class ZImageControl(_Controller):
    def install(self) -> list[Any]:
        net = self.run.info.network
        self.net = net
        main = places(len(self.m.control_layers), len(net.layers))
        ref = places(len(self.m.control_noise_refiner), len(net.noise_refiner))
        points: dict[str, Any] = {"zimage.noise_refiner.pre": self._refiner, "zimage.layers.pre": self._layers}
        points.update({f"zimage.noise_refiner.block.{i}.post": functools.partial(self._skip, "refiner", j) for j, i in enumerate(ref)})
        points.update({f"zimage.layers.block.{i}.post": functools.partial(self._skip, "main", j) for j, i in enumerate(main)})
        return self._attach(points)

    def _tokens(self, hidden: torch.Tensor, ctx: Any) -> torch.Tensor:
        """The embedded control tokens, laid out (and padded with the network's pad token) like the image tokens."""
        m, net = self.m, self.net
        p = net.cfg.patch
        nb, lx = hidden.shape[0], hidden.shape[1]
        emb = m.control_all_x_embedder[f"{p}-1"]
        latent = _context(self._hint(nb, hidden.device, emb.weight.dtype), m.in_features // (p * p), "Z-Image Fun ControlNet")
        c, h, w = latent.shape[1:]
        ht, wt = h // p, w // p
        if (ht, wt) != tuple(ctx.extras.get("grid", (ht, wt))):
            raise g.ModelLoadError(f"Z-Image Fun ControlNet: control latent {w}x{h} does not match the sampled latent")
        tokens = latent.reshape(nb, c, ht, p, wt, p).permute(0, 2, 4, 3, 5, 1).reshape(nb, ht * wt, p * p * c)
        pad = lx - ht * wt
        if pad:
            tokens = torch.cat([tokens, tokens[:, -1:].expand(nb, pad, -1)], dim=1)
        out = emb(tokens).to(hidden.dtype)
        if pad:
            out[:, ht * wt:] = net.x_pad_token.to(out.dtype)
        return out

    def _refiner(self, hidden: torch.Tensor, ctx: Any) -> torch.Tensor:
        self.state = {}
        scales = self.c.scales
        if scales is None:
            return hidden
        step = ctx.extras["block_call"]
        stack = "control_layers" if getattr(self.m, "refiner_from_layers", False) else "control_noise_refiner"
        c = getattr(self.m, f"{stack}_before")(self._tokens(hidden, ctx)) + hidden
        skips = []
        after = getattr(self.m, f"{stack}_after")
        for j, block in enumerate(getattr(self.m, stack)):
            c = step(block, c, j)
            skips.append(after[str(j)](c))
        self.state = {"refiner": skips, "control": c, "scales": scales}
        self.c.forwards += 1
        return hidden

    def _layers(self, unified: torch.Tensor, ctx: Any) -> torch.Tensor:
        st = self.state
        if "control" not in st:
            return unified
        # [refined control tokens, refined caption tokens]: the joint sequence with the image tokens replaced.
        c = unified.clone()
        for i, n in enumerate(ctx.extras["image_lengths"]):
            c[i, :n] = st["control"][i, :n]
        step = ctx.extras["block_call"]
        c = self.m.control_layers_before(c) + unified
        skips = []
        for j, block in enumerate(self.m.control_layers):
            c = step(block, c, j)
            skips.append(self.m.control_layers_after[str(j)](c))
        st["main"] = skips
        del st["control"]
        return unified


# --- Qwen-Image (20B, 2512) ------------------------------------------------------------------------------------------


def _qwen_module(dim: int, heads: int, head_dim: int, in_features: int, count: int) -> nn.Module:
    from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformerBlock

    from graft_core.families.qwen_image.network import QwenAttnProcessor

    class ControlBlock(QwenImageTransformerBlock):
        def __init__(self):
            super().__init__(dim=dim, num_attention_heads=heads, attention_head_dim=head_dim)
            self.attn.set_processor(QwenAttnProcessor())

    class QwenImageFunUnion(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features = in_features
            self.control_img_in = nn.Linear(in_features, dim)
            self.control_blocks = nn.ModuleList([ControlBlock() for _ in range(count)])
            _proj_modules(self, "control_blocks", dim, count)

    return QwenImageFunUnion()


def _qwen_detect(keys: list[str], _meta: dict[str, Any]) -> bool:
    _, keys = _strip(keys)
    return "control_img_in.weight" in keys and "control_blocks.0.txt_mod.1.weight" in keys


def _qwen_load(path: Path) -> nn.Module:
    shapes = _shapes(path)
    prefix, _ = _strip(list(shapes))
    shapes = {k[len(prefix):]: v for k, v in shapes.items()}
    dim = int(shapes["control_img_in.weight"][0])
    head = int(shapes["control_blocks.0.attn.norm_q.weight"][0])
    return _load(path, lambda: _qwen_module(dim, dim // head, head, int(shapes["control_img_in.weight"][1]),
                                            _count(list(shapes), "control_blocks.")))


class QwenImageControl(_Controller):
    def install(self) -> list[Any]:
        net = self.run.info.network
        main = places(len(self.m.control_blocks), len(net.transformer_blocks))
        points: dict[str, Any] = {"qwen_image.blocks.pre": self._pre}
        points.update({f"qwen_image.blocks.block.{i}.post": functools.partial(self._skip, "main", j) for j, i in enumerate(main)})
        return self._attach(points)

    def _pre(self, state: tuple, ctx: Any) -> tuple:
        from graft_core.families.qwen_image.network import pack

        self.state = {}
        scales = self.c.scales
        if scales is None:
            return state
        enc, hid = state
        nb = hid.shape[0]
        m = self.m
        latent = _context(self._hint(nb, hid.device, m.control_img_in.weight.dtype), m.in_features // 4, "Qwen-Image Fun ControlNet")
        _, _, hh, ww = ctx.extras.get("latent_shape", latent.shape)
        ph, pw = hh - latent.shape[-2], ww - latent.shape[-1]
        if ph or pw:
            latent = torch.nn.functional.pad(latent, (0, pw, 0, ph), mode="circular")
        tokens = pack(latent)
        if tokens.shape[1] != hid.shape[1]:
            raise g.ModelLoadError("Qwen-Image Fun ControlNet: the control tokens do not match the image tokens (condition images "
                                   "in the same call are not supported)")
        step = ctx.extras["block_call"]
        c = m.control_blocks_before(m.control_img_in(tokens).to(hid.dtype)) + hid
        st = (enc, c)
        skips = []
        for j, block in enumerate(m.control_blocks):
            st = step(block, st, j)
            skips.append(m.control_blocks_after[str(j)](st[1]))
        self.state = {"main": skips, "scales": scales}
        self.c.forwards += 1
        return state


# --- Qwen-Image 2.1 --------------------------------------------------------------------------------------------------


def _qwen21_module(cfg, in_features: int, count: int) -> nn.Module:
    from graft_core.families.qwen_image21.network import Block

    class QwenImage21FunUnion(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features = in_features
            self.control_img_in = nn.Linear(in_features, cfg.inner)
            self.control_blocks = nn.ModuleList([Block(cfg) for _ in range(count)])
            _proj_modules(self, "control_blocks", cfg.inner, count)

    return QwenImage21FunUnion()


def _qwen21_detect(keys: list[str], _meta: dict[str, Any]) -> bool:
    _, keys = _strip(keys)
    return "control_img_in.weight" in keys and "control_blocks.0.img_mlp.gate_up.weight" in keys


def _qwen21_load(path: Path) -> nn.Module:
    from graft_core.families.qwen_image21.network import NetConfig

    shapes = _shapes(path)
    prefix, _ = _strip(list(shapes))
    shapes = {k[len(prefix):]: v for k, v in shapes.items()}
    inner = int(shapes["control_img_in.weight"][0])
    cfg = NetConfig(inner=inner, head_dim=int(shapes["control_blocks.0.attn.norm_q.weight"][0]),
                    mlp_hidden=int(shapes["control_blocks.0.img_mlp.gate_up.weight"][0]) // 2)
    return _load(path, lambda: _qwen21_module(cfg, int(shapes["control_img_in.weight"][1]), _count(list(shapes), "control_blocks.")))


class _Bound:
    """A control block called through the network's block call, with a prefix KV cache of its own."""

    def __init__(self, owner: QwenImage21Control, block: nn.Module, j: int):
        self.owner, self.block, self.j = owner, block, j

    def __call__(self, x, modulation, rope, rows, plan, _index):
        return self.block(x, modulation, rope, rows, self.owner.plan(plan), self.j)


class QwenImage21Control(_Controller):
    def install(self) -> list[Any]:
        net = self.run.info.network
        rec = self.c.record
        handle = getattr(self.run.info, "model", None)
        cached = bool((getattr(handle, "descriptor", None) or {}).get("kv_cache", True)) and bool(getattr(net, "causal_condition", False))
        if cached and (float(rec.get("start_percent", 0.0)) > 0.0 or float(rec.get("end_percent", 1.0)) < 1.0):
            raise g.UserError("Qwen-Image 2.1 Fun ControlNet: a control that starts or ends during sampling needs the loader's "
                              "kv_cache off (the text prefix is cached from the first step)")
        self.caches: dict[int, Any] = {}
        self.seen: set[tuple | None] = set()  # the strengths of the calls that computed the text prefix
        main = places(len(self.m.control_blocks), len(net.transformer_blocks))
        points: dict[str, Any] = {"qwen_image21.pre": self._pre}
        points.update({f"qwen_image21.block.{i}.post": functools.partial(self._skip, "main", j) for j, i in enumerate(main)})
        return [*self._attach(points), self.caches.clear]

    def plan(self, plan: Any) -> Any:
        from graft_core.families.qwen_image21.network import KVCache

        if plan.cache is None:
            return plan
        cache = self.caches.get(id(plan.cache))
        if cache is None:
            cache = self.caches[id(plan.cache)] = KVCache(len(self.m.control_blocks))
        if plan.mode == "cached" and not cache.filled:
            raise g.UserError("Qwen-Image 2.1 Fun ControlNet: a control that starts after the first step needs the loader's "
                              "kv_cache off (the control stream's text keys were not computed)")
        return dataclasses.replace(plan, cache=cache)

    def _pre(self, joint: torch.Tensor, ctx: Any) -> torch.Tensor:
        self.state = {}
        scales = self.c.scales
        # The skips also reach the text prefix, which a KV-cached call takes from the first step: exact only while the
        # control's strength stays what it was then (the reference turns the cache off with a control).
        key = None if scales is None else tuple(scales.tolist())
        if not ctx.extras.get("cached"):
            self.seen.add(key)
        elif key not in self.seen:
            raise g.UserError("Qwen-Image 2.1 Fun ControlNet: a control that starts or ends during sampling needs the loader's "
                              "kv_cache off (the cached text prefix was computed with another control strength)")
        if scales is None:
            return joint
        m = self.m
        nb = joint.shape[0]
        n = int(ctx.extras["target_tokens"])
        latent = _context(self._hint(nb, joint.device, m.control_img_in.weight.dtype), m.in_features, "Qwen-Image 2.1 Fun ControlNet")
        tokens = latent.flatten(2).transpose(1, 2)
        if tokens.shape[1] != n:
            raise g.ModelLoadError("Qwen-Image 2.1 Fun ControlNet: the control tokens do not match the target image")
        control = torch.zeros_like(joint)
        control[:, -n:] = m.control_img_in(tokens).to(joint.dtype)
        step = ctx.extras["block_call"]
        c = m.control_blocks_before(control) + joint
        skips = []
        for j, block in enumerate(m.control_blocks):
            c = step(_Bound(self, block, j), c, j)
            skips.append(m.control_blocks_after[str(j)](c))
        self.state = {"main": skips, "scales": scales}
        self.c.forwards += 1
        return joint


# Header rules: a control patch file is listed as a model patch of its family wherever it is stored.
g.model_rule("model_patch", arch="zimage", prefixes=list(PREFIXES),
             tensors=[{"name": "control_all_x_embedder.2-1.weight", "shape": [3840, -1]},
                      {"name": "control_layers.0.before_proj.weight", "shape": [3840, 3840]}],
             description="Z-Image Fun ControlNet Union")
g.model_rule("model_patch", arch="qwen_image", prefixes=list(PREFIXES),
             tensors=[{"name": "control_img_in.weight", "shape": [3072, -1]}, {"name": "control_blocks.0.txt_mod.1.weight"}],
             description="Qwen-Image Fun ControlNet Union")
g.model_rule("model_patch", arch="qwen_image21", prefixes=list(PREFIXES),
             tensors=[{"name": "control_img_in.weight", "shape": [4096, -1]}, {"name": "control_blocks.0.img_mlp.gate_up.weight"}],
             description="Qwen-Image 2.1 Fun ControlNet Union")

register_control(ControlKind("fun_union_zimage", "Z-Image Fun ControlNet Union", ("zimage",), _zimage_detect, _zimage_load,
                             "latent", ZImageControl, _zimage_check))
register_control(ControlKind("fun_union_qwen_image", "Qwen-Image Fun ControlNet Union", ("qwen_image",), _qwen_detect, _qwen_load,
                             "latent", QwenImageControl))
register_control(ControlKind("fun_union_qwen_image21", "Qwen-Image 2.1 Fun ControlNet Union", ("qwen_image21",), _qwen21_detect,
                             _qwen21_load, "latent", QwenImage21Control))
