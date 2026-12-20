"""Where each adapter lands: index of the live module names a LoRA file can name (node-catalog.md 4.5).

The live modules are diffusers / Hugging Face modules. Files name them in their own schemes (`keys`):

- SDXL UNet: LDM names map through the LDM -> diffusers map traced from diffusers' converter over the base
  checkpoint's own key list (`loading.keymap`); diffusers names map to themselves.
- FLUX transformer: reference (BFL) names map through the reference -> diffusers converter, traced row by row:
  every tensor of the base file's key list is replaced by a column of row codes, the converter runs on those,
  and each converted tensor's codes say which source rows it holds. Fused projections (`img_attn.qkv` ->
  `to_q`/`to_k`/`to_v`, `linear1` -> q, k, v and `proj_mlp`) and the scale/shift swap of `norm_out` fall out
  of that trace exactly; nothing is hand-written. XLabs names translate to reference names first.
- Text encoders: Hugging Face CLIP / T5 module names, with or without the `text_model.` wrapper.

A `Source` is one module as the file sees it (a fused qkv); its `targets` are the live modules it feeds, each with
the source rows it takes (`runs`) unless it takes all of them in order. The other way round, a split source (a
diffusers `to_q`) may feed a slice of a fused live module (`qkv`): its target has `into` = (first row, rows), and the
adapter's delta lands in those rows only (`split_into_fused`, for families whose network fuses what LoRA files split:
Z-Image, MOSS).
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from graft_core.configs import load_config
from graft_core.family.registry import find_family
from graft_core.loading.keymap import module_map, trace_ldm_unet, underscored
from graft_core.loading.meta import empty_module
from graft_core.loading.state_dict import read_header, strip_prefixes

UNET_PREFIX = "model.diffusion_model."
FLUX_PREFIXES = ("model.diffusion_model.", "diffusion_model.")
_CODE = 1 << 20  # row codes: key index * _CODE + row (exact in float64)

# XLabs processor names -> (reference module, first row it covers).
_XLABS = (
    (re.compile(r"^double_blocks\.(\d+)\.processor\.qkv_lora1$"), "double_blocks.{}.img_attn.qkv"),
    (re.compile(r"^double_blocks\.(\d+)\.processor\.qkv_lora2$"), "double_blocks.{}.txt_attn.qkv"),
    (re.compile(r"^double_blocks\.(\d+)\.processor\.proj_lora1$"), "double_blocks.{}.img_attn.proj"),
    (re.compile(r"^double_blocks\.(\d+)\.processor\.proj_lora2$"), "double_blocks.{}.txt_attn.proj"),
    (re.compile(r"^single_blocks\.(\d+)\.processor\.qkv_lora$"), "single_blocks.{}.linear1"),
    (re.compile(r"^single_blocks\.(\d+)\.processor\.proj_lora$"), "single_blocks.{}.linear2"),
)


@dataclass(frozen=True)
class Target:
    """A live module, or a part of it, that a source feeds."""

    component: str  # unet | transformer | clip_l | clip_g | t5
    module: str  # path in the live module
    shape: tuple[int, ...]  # its weight shape
    runs: tuple[tuple[int, int, int], ...] | None = None  # (target row, source row, count); None = all rows in order
    into: tuple[int, int] | None = None  # a split source's slice of a fused module: (first row, rows)

    def source_rows(self) -> torch.Tensor | None:
        if self.runs is None:
            return None
        return torch.cat([torch.arange(src, src + n) for _, src, n in sorted(self.runs)])


@dataclass
class Source:
    """One module as a LoRA file names it: how many rows it has and the live modules they go to."""

    rows: int
    targets: list[Target]


@dataclass
class ComponentIndex:
    """The modules of one component by every name a LoRA file gives them."""

    component: str
    sources: dict[str, Source] = field(default_factory=dict)  # dotted and underscored path forms
    styles: dict[str, dict[str, Source]] = field(default_factory=dict)  # file style -> names resolved differently
    absent: dict[str, str] = field(default_factory=dict)  # names a family declares not taking LoRA here -> why (skipped, reported)

    def mark_absent(self, names: Iterable[str], why: str) -> None:
        for name in names:
            self.absent.setdefault(name, why)
            self.absent.setdefault(underscored(name), why)

    def add(self, names: tuple[str, ...], source: Source, *, style: str | None = None) -> None:
        table = self.sources if style is None else self.styles.setdefault(style, {})
        for name in names:
            table.setdefault(name, source)
            table.setdefault(underscored(name), source)

    def get(self, path: str, style: str = "default") -> Source | None:
        """The source a file path names: the style's own entry first, then the shared one; a dotted path that splits a
        name at its underscores (`to.q`) is tried in the flattened form too."""
        for table in (self.styles.get(style), self.sources):
            if table:
                hit = table.get(path)
                if hit is None and "." in path:
                    hit = table.get(underscored(path))
                if hit is not None:
                    return hit
        return None


@dataclass
class TargetIndex:
    family: str  # sdxl | flux1
    namespaces: dict[str, ComponentIndex]  # "model" | "te1" | "te2" -> index

    def resolve(self, namespace: str, path: str, style: str = "default") -> Source | None:
        """The source module a file path names (an adapter covers its rows from 0), or None. `style`: the file's
        `keys.file_style`."""
        index = self.namespaces.get(namespace)
        if index is None:
            return None
        if self.family == "flux1" and namespace == "model":
            for pattern, template in _XLABS:
                m = pattern.match(path)
                if m:
                    path = template.format(m.group(1))
                    break
        return index.get(path, style)

    def absent(self, namespace: str, path: str) -> str | None:
        """Why the family skips adapters for `path` (`ComponentIndex.absent`), or None."""
        index = self.namespaces.get(namespace)
        return None if index is None else (index.absent.get(path) or index.absent.get(underscored(path)))


def weight_shapes(model: nn.Module) -> dict[str, tuple[int, ...]]:
    """Module path -> weight shape for every module with a weight tensor (meta modules included)."""
    out = {}
    for name, module in model.named_modules():
        w = getattr(module, "weight", None)
        if name and isinstance(w, torch.Tensor):
            out[name] = tuple(w.shape)
    return out


def direct_index(component: str, shapes: Mapping[str, tuple[int, ...]], *, wrapper: str | None = None) -> ComponentIndex:
    """Every module under its own name (and `wrapper.` + name, for towers that may or may not be wrapped)."""
    index = ComponentIndex(component)
    for name, shape in shapes.items():
        source = Source(shape[0], [Target(component, name, shape)])
        names = (name,)
        if wrapper and not name.startswith(wrapper + "."):
            names = (name, f"{wrapper}.{name}")
        elif wrapper:
            names = (name, name[len(wrapper) + 1:])
        index.add(names, source)
    return index


def split_into_fused(index: ComponentIndex, fused: str, parts: tuple[str, ...] = ("to_q", "to_k", "to_v"),
                     rows: tuple[int, ...] | None = None) -> int:
    """For every live module named `<prefix>.<fused>` in `index`, add the split names `<prefix>.<part>` (each part
    taking `rows[i]` rows in order; equal shares by default) as sources that land in their slice of it. Names the index
    already has are left alone. Returns the number of fused modules found."""
    found = 0
    tail = "." + fused
    for name, source in list(index.sources.items()):
        if not name.endswith(tail) or len(source.targets) != 1 or source.targets[0].runs is not None:
            continue
        target = source.targets[0]
        if target.module != name:
            continue  # the underscored alias of a module already seen
        sizes = rows or (target.shape[0] // len(parts),) * len(parts)
        if sum(sizes) != target.shape[0]:
            raise ValueError(f"{name}: parts {sizes} do not add up to its {target.shape[0]} rows")
        prefix, start = name[: -len(tail)], 0
        for part, n in zip(parts, sizes):
            split = f"{prefix}.{part}"
            if split not in index.sources:
                index.add((split,), Source(n, [replace(target, into=(start, n))]))
            start += n
        found += 1
    return found


# -- SDXL ----------------------------------------------------------------------------------------------------

def sdxl_unet_index(base: Path, shapes: Mapping[str, tuple[int, ...]]) -> ComponentIndex:
    header, _ = read_header(base)
    unet = {k[len(UNET_PREFIX):]: v.shape for k, v in header.items() if k.startswith(UNET_PREFIX)}
    traced = module_map(trace_ldm_unet(unet, load_config("sdxl", "unet")))
    index = direct_index("unet", shapes)
    for ldm, diffusers in traced.items():
        if diffusers in shapes:
            index.add((ldm,), index.sources[diffusers])
    return index


# -- FLUX ----------------------------------------------------------------------------------------------------

def trace_flux_rows(base: Path) -> dict[str, list[tuple[str, int, int, int]]]:
    """Reference module -> [(diffusers module, target row, source row, count)] from the converter (module doc)."""
    from diffusers.loaders.single_file_utils import convert_flux_transformer_checkpoint_to_diffusers

    header, _ = read_header(base)
    table = strip_prefixes(header, FLUX_PREFIXES)
    keys = sorted(table)
    probes = {}
    for i, key in enumerate(keys):
        rows = table[key].shape[0] if table[key].shape else 1
        probes[key] = (torch.arange(rows, dtype=torch.float64) + i * _CODE).reshape(rows, 1)
    converted = convert_flux_transformer_checkpoint_to_diffusers(dict(probes))
    out: dict[str, list[tuple[str, int, int, int]]] = {}
    for new_key, codes in converted.items():
        if not new_key.endswith(".weight") or codes.dim() != 2 or codes.shape[1] != 1:
            continue
        flat = codes.flatten().long().numpy()
        # Runs of consecutive rows of one source key: break wherever the code does not step by one.
        breaks = np.flatnonzero(np.diff(flat) != 1) + 1
        for start, end in zip(np.concatenate(([0], breaks)), np.concatenate((breaks, [len(flat)])), strict=True):
            src_key = keys[int(flat[start]) // _CODE]
            if src_key.endswith(".weight"):
                out.setdefault(src_key[: -len(".weight")], []).append(
                    (new_key[: -len(".weight")], int(start), int(flat[start]) % _CODE, int(end - start)))
    return out


def flux_transformer_index(base: Path, shapes: Mapping[str, tuple[int, ...]]) -> ComponentIndex:
    index = direct_index("transformer", shapes)
    for ref, runs in trace_flux_rows(base).items():
        by_target: dict[str, list[tuple[int, int, int]]] = {}
        for module, dst, src, n in runs:
            by_target.setdefault(module, []).append((dst, src, n))
        targets = [Target("transformer", m, shapes[m], tuple(parts)) for m, parts in by_target.items() if m in shapes]
        if not targets:
            continue
        rows = max(src + n for parts in by_target.values() for _, src, n in parts)
        if len(targets) == 1 and targets[0].runs == ((0, 0, rows),) and targets[0].shape[0] == rows:
            targets = [replace(targets[0], runs=None)]
        index.add((ref,), Source(rows, targets))
    return index


# -- meta modules and the cache ------------------------------------------------------------------------------

def _clip_shapes(name: str, with_projection: bool = False) -> dict[str, tuple[int, ...]]:
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection

    cls = CLIPTextModelWithProjection if with_projection else CLIPTextModel
    return weight_shapes(empty_module(lambda: cls(CLIPTextConfig.from_dict(load_config(name)))))


def _t5_shapes() -> dict[str, tuple[int, ...]]:
    from transformers import T5Config, T5EncoderModel

    return weight_shapes(empty_module(lambda: T5EncoderModel(T5Config.from_dict(load_config("t5-xxl")))))


def _unet_shapes() -> dict[str, tuple[int, ...]]:
    from diffusers import UNet2DConditionModel

    return weight_shapes(empty_module(lambda: UNet2DConditionModel.from_config(load_config("sdxl", "unet"))))


def _flux_shapes(variant: str) -> dict[str, tuple[int, ...]]:
    from diffusers import FluxTransformer2DModel

    config = load_config("flux1-dev" if variant == "dev" else "flux1-schnell")
    return weight_shapes(empty_module(lambda: FluxTransformer2DModel.from_config(config)))


_lock = threading.RLock()
_cache: dict[tuple, object] = {}


def _cached(key: tuple, build: Callable[[], Any]) -> Any:
    with _lock:
        if key not in _cache:
            _cache[key] = build()
        return _cache[key]


def family_of(arch: str) -> str:
    """The family root of `arch` (`flux1.dev` -> `flux1`); an arch no family registered is its first segment."""
    spec = find_family(arch)
    return spec.arch if spec is not None else arch.split(".")[0]


def _lora_spec(arch: str):
    spec = find_family(arch)
    if spec is None or spec.lora is None:
        raise ValueError(f"no LoRA support for the {arch} architecture")
    return spec


def model_index(arch: str, base: str | Path) -> ComponentIndex:
    """The diffusion network's index; `base` is its weights file (its key list drives the trace)."""
    return _lora_spec(arch).lora(arch, Path(base))["model"]


def clip_indexes(arch: str) -> dict[str, ComponentIndex]:
    """Namespace -> text encoder index (te1 = CLIP-L; te2 = CLIP-G for SDXL, T5-XXL for FLUX)."""
    return _lora_spec(arch).lora(arch, None)


def _model_key(arch: str, base: Path) -> tuple:
    stat = base.stat()
    return ("model", arch, str(base), stat.st_size, stat.st_mtime_ns)


def cached_index(arch: str, base: Path, build: Callable[[], ComponentIndex]) -> ComponentIndex:
    """The index `build()` makes for the weights file `base` of a model of `arch`, kept until the file changes."""
    return _cached(_model_key(arch, base), build)


def sdxl_model_index(arch: str, base: Path) -> ComponentIndex:
    return _cached(_model_key(arch, base), lambda: sdxl_unet_index(base, _cached(("shapes", "unet"), _unet_shapes)))


def flux_model_index(arch: str, base: Path) -> ComponentIndex:
    variant = "schnell" if arch.endswith(".schnell") else "dev"
    return _cached(_model_key(arch, base), lambda: flux_transformer_index(base, _cached(("shapes", "flux", variant), lambda: _flux_shapes(variant))))


def _clip_l_index() -> ComponentIndex:
    clip_l = _cached(("shapes", "clip_l"), lambda: _clip_shapes("clip-l"))
    return _cached(("clip", "clip_l"), lambda: direct_index("clip_l", clip_l, wrapper="text_model"))


def sdxl_clip_indexes() -> dict[str, ComponentIndex]:
    clip_g = _cached(("shapes", "clip_g"), lambda: _clip_shapes("clip-g", with_projection=True))
    return {"te1": _clip_l_index(), "te2": _cached(("clip", "clip_g"), lambda: direct_index("clip_g", clip_g, wrapper="text_model"))}


def flux_clip_indexes() -> dict[str, ComponentIndex]:
    return {"te1": _clip_l_index(), "te2": _cached(("clip", "t5"), lambda: direct_index("t5", _cached(("shapes", "t5"), _t5_shapes)))}
