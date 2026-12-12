"""kohya / LyCORIS LoCon adapters on SDXL: key mapping through the traced LDM map, merge and unmerge.

Adapter files name modules in flattened form: `lora_unet_<module>` with LDM (`input_blocks_4_1_...`) or
diffusers (`down_blocks_1_attentions_0_...`) module paths, `lora_te1_<module>` / `lora_te2_<module>`
with Hugging Face CLIP module paths. The UNet's LDM names are mapped through the map traced from
diffusers' converter (`leaxer_core.loading.keymap`), never through a hand-written table.

Supported here: plain LoRA (`up @ down * alpha / rank`) and LoCon (4-D conv `down [r, in, k, k]`
with `up [out, r, 1, 1]`). Other adapter kinds (Tucker `lora_mid`, LoHa, LoKr, full diff) are
reported as unsupported, never silently skipped; so is a LoRA group with any suffix beyond
`lora_down.weight`, `lora_up.weight` and `alpha` (DoRA's `dora_scale`, for one), since merging it
as plain LoRA would drop that tensor. Merging adds the delta in fp32 and keeps the original
weight on the CPU, so unmerging restores it bit-exactly.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import torch
from torch import nn

from leaxer_core.loading.keymap import module_map, underscored

_LORA = ("lora_down.weight", "lora_up.weight")
_LORA_SUFFIXES = frozenset((*_LORA, "alpha"))
_KIND_MARKERS = {
    "lora_mid.weight": "locon_tucker",
    "hada_w1_a": "loha",
    "lokr_w1": "lokr",
    "lokr_w1_a": "lokr",
    "diff": "diff",
    "dora_scale": "dora",
}
_COMPONENTS = {"lora_unet_": "unet", "lora_te1_": "clip_l", "lora_te2_": "clip_g"}


@dataclass
class MappingReport:
    adapters: int = 0
    matched: Counter = field(default_factory=Counter)
    unmatched: list[str] = field(default_factory=list)
    unsupported: list[tuple[str, str]] = field(default_factory=list)
    shape_errors: list[str] = field(default_factory=list)
    stray_keys: list[str] = field(default_factory=list)
    conv_adapters: int = 0

    @property
    def ok(self) -> bool:
        return not (self.unmatched or self.unsupported or self.shape_errors or self.stray_keys)


def group_adapters(keys: Iterable[str]) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Adapter name -> {suffix: key}; keys that are not `<name>.<suffix>` are returned as strays."""
    groups: dict[str, dict[str, str]] = {}
    strays: list[str] = []
    for key in keys:
        name, dot, suffix = key.partition(".")
        if not dot or not name.startswith(tuple(_COMPONENTS)):
            strays.append(key)
            continue
        groups.setdefault(name, {})[suffix] = key
    return groups, strays


def adapter_kind(suffixes: Mapping[str, str]) -> str:
    """`lora` only for exactly down + up (+ alpha); anything else names what makes it unsupported."""
    for marker, kind in _KIND_MARKERS.items():
        if any(s.startswith(marker) for s in suffixes):
            return kind
    if not all(s in suffixes for s in _LORA):
        return "unknown"
    extra = sorted(set(suffixes) - _LORA_SUFFIXES)
    return f"lora with extra {', '.join(extra)}" if extra else "lora"


def build_index(unet_param_map: Mapping[str, str], models: Mapping[str, nn.Module]):
    """Flattened adapter name -> (component, module path) for every weight-bearing module.

    `unet_param_map` is the traced LDM -> diffusers parameter map (`loading.keymap.trace_ldm_unet`).
    """
    index: dict[str, tuple[str, str]] = {}
    for ldm, diffusers in module_map(unet_param_map).items():
        index["lora_unet_" + underscored(ldm)] = ("unet", diffusers)
    prefixes = {v: k for k, v in _COMPONENTS.items()}
    for component, model in models.items():
        for name, module in model.named_modules():
            if name and isinstance(getattr(module, "weight", None), torch.Tensor):
                index.setdefault(prefixes[component] + underscored(_canonical(component, model, name)), (component, name))
    return index


def _canonical(component: str, model: nn.Module, name: str) -> str:
    """Adapter files name CLIP modules `text_model.*` whether or not the class wraps the tower."""
    if component != "unet" and not hasattr(model, "text_model") and not name.startswith("text_model."):
        return "text_model." + name
    return name


def delta_shape(shapes: Mapping[str, tuple[int, ...]], group: Mapping[str, str]) -> tuple[int, ...]:
    down, up = shapes[group["lora_down.weight"]], shapes[group["lora_up.weight"]]
    return (up[0], *down[1:])


def map_adapters(
    shapes: Mapping[str, tuple[int, ...]], index: Mapping[str, tuple[str, str]], models: Mapping[str, nn.Module]
) -> tuple[dict[str, tuple[str, str]], MappingReport]:
    """Match every adapter of a file (given its tensor shapes) to a target module, with a full report."""
    groups, strays = group_adapters(shapes)
    report = MappingReport(adapters=len(groups), stray_keys=strays)
    matches: dict[str, tuple[str, str]] = {}
    for name, group in sorted(groups.items()):
        kind = adapter_kind(group)
        if kind != "lora":
            report.unsupported.append((name, kind))
            continue
        target = index.get(name)
        if target is None:
            report.unmatched.append(name)
            continue
        component, module_name = target
        weight = models[component].get_submodule(module_name).weight
        want = delta_shape(shapes, group)
        if tuple(weight.shape) != want and weight.numel() != _numel(want):
            report.shape_errors.append(f"{name}: delta {want} vs weight {tuple(weight.shape)}")
            continue
        if len(shapes[group["lora_down.weight"]]) == 4 and shapes[group["lora_down.weight"]][2:] != (1, 1):
            report.conv_adapters += 1
        report.matched[component] += 1
        matches[name] = target
    return matches, report


def compute_delta(tensors: Mapping[str, torch.Tensor], name: str, device) -> torch.Tensor:
    """`up @ down * alpha / rank` in fp32 (conv: flattened, reshaped to the conv kernel)."""
    down = tensors[f"{name}.lora_down.weight"].to(device, torch.float32)
    up = tensors[f"{name}.lora_up.weight"].to(device, torch.float32)
    rank = down.shape[0]
    alpha = tensors.get(f"{name}.alpha")
    scale = float(alpha) / rank if alpha is not None else 1.0
    if down.dim() == 4:
        if up.shape[2:] != (1, 1):
            raise ValueError(f"{name}: LoCon up weight must be 1x1, got {tuple(up.shape)}")
        delta = (up.flatten(1) @ down.flatten(1)).reshape(up.shape[0], *down.shape[1:])
    else:
        delta = up @ down
    return delta * scale


@torch.no_grad()
def merge(
    models: Mapping[str, nn.Module],
    tensors: Mapping[str, torch.Tensor],
    matches: Mapping[str, tuple[str, str]],
    *,
    strength_model: float,
    strength_clip: float,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Add every matched delta in place; returns the CPU backups that `unmerge` restores."""
    backups = []
    for name, (component, module_name) in matches.items():
        strength = strength_model if component == "unet" else strength_clip
        if strength == 0.0:
            continue
        weight = models[component].get_submodule(module_name).weight
        delta = compute_delta(tensors, name, weight.device).reshape(weight.shape)
        backups.append((weight, weight.detach().to("cpu", copy=True)))
        weight.copy_((weight.float() + delta * strength).to(weight.dtype))
    return backups


@torch.no_grad()
def unmerge(backups: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    for weight, original in backups:
        weight.copy_(original.to(weight.device))


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n
