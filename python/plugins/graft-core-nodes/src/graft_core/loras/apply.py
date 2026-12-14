"""Apply and remove patch sets on live modules (node-catalog.md 4.5).

- **Merge** (fp16 / bf16 / fp32 weights): the delta is added in float32 and written back in the weight's dtype;
  the original weight is copied to the CPU first, and removing the patch set copies it back (bit-exact).
- **Side path** (fp8 `CastLinear`, GGUF, NF4 and anything else that is not a plain float weight, or on request):
  the weight is never touched; a forward hook adds `s * up(down(x))` (conv analog) for LoRA / LoCon, or
  `x @ dW` with the dense delta for the other kinds, in the module's output dtype.

A split source feeding a slice of a fused module (`Target.into`) adds its delta, bias and side term in those rows only.

The applied state lives on the root module (`PatchState`), keyed by the ordered patch signature, so a module
rebuilt by the model manager starts clean, the same patch set is never applied twice, and a longer stack whose
start is already applied only adds the rest. A different set restores the base first.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import torch
from torch import nn

from graft_core.loras.adapters import F32, dora_weight, side_dense, side_lowrank
from graft_core.loras.mapping import Placement, Planned

log = logging.getLogger("graft.node")
STATE_ATTR = "_graft_patch_state"
_MERGEABLE = (torch.float16, torch.bfloat16, torch.float32)


@dataclass
class Patch:
    """One file's planned adapters with a strength; `side` forces the side path."""

    signature: tuple
    planned: Sequence[Planned]
    strength: float
    side: bool = False


@dataclass
class PatchState:
    signature: tuple = ()
    backups: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor | None]] = field(default_factory=dict)
    hooks: dict[tuple[str, str], SideHook] = field(default_factory=dict)


class SideHook:
    """Forward hook summing side terms onto a module's output."""

    def __init__(self, module: nn.Module):
        self.terms: list[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = []
        self.handle = module.register_forward_hook(self)

    def __call__(self, module: nn.Module, args: tuple, output: torch.Tensor) -> torch.Tensor:
        x = args[0]
        for term in self.terms:
            output = output + term(x, output)
        return output


class _Cached:
    """Adapter tensors cast once per (device, dtype) for the side path."""

    def __init__(self, tensors: Mapping[str, torch.Tensor | None]):
        self.cpu, self.copies = dict(tensors), {}

    def on(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor | None]:
        key = (device, dtype)
        if key not in self.copies:
            self.copies[key] = {k: None if v is None else v.to(device, dtype) for k, v in self.cpu.items()}
        return self.copies[key]


def _conv_args(module: nn.Module) -> dict | None:
    if isinstance(module, nn.Conv2d):
        return {"stride": module.stride, "padding": module.padding, "dilation": module.dilation}
    return None


def mergeable(module: nn.Module) -> bool:
    w = getattr(module, "weight", None)
    return (isinstance(w, torch.Tensor) and type(w) in (torch.Tensor, nn.Parameter) and w.dtype in _MERGEABLE
            and getattr(w, "quant_type", None) is None and getattr(module, "compute_dtype", w.dtype) == w.dtype)


def plain_weight(module: nn.Module) -> torch.Tensor:
    """The module's weight as float32, dequantising GGUF / NF4 storage when needed (for DoRA on the side path)."""
    from graft_core.loading.gguf import dequantize, is_quantized

    w = module.weight
    if is_quantized(w):
        return dequantize(w, F32)
    if type(w).__name__ == "Params4bit":
        import bitsandbytes.functional as bnbf

        return bnbf.dequantize_4bit(w.data, w.quant_state).float()
    return w.float()


def _rows(t: torch.Tensor | None, p: Placement) -> torch.Tensor | None:
    if t is None or p.rows is None:
        return t
    return t[p.rows.to(t.device)]


def _into(t: torch.Tensor | None, p: Placement) -> torch.Tensor | None:
    """A split source's rows placed in its slice of the fused module's rows (zeros elsewhere); others unchanged."""
    if t is None or p.target.into is None:
        return t
    start, n = p.target.into
    full = t.new_zeros((p.target.shape[0], *t.shape[1:]))
    full[start : start + n] = t
    return full


def _target_delta(planned: Planned, p: Placement, device) -> torch.Tensor:
    delta = _rows(planned.adapter.delta(device), p)
    if p.target.into is not None:
        delta = _into(delta.reshape(p.target.into[1], *p.target.shape[1:]), p)
    return delta.reshape(p.target.shape)


def _magnitude(planned: Planned, p: Placement) -> torch.Tensor | None:
    m = planned.adapter.dora
    if m is None:
        return None
    return _rows(m.reshape(-1, *m.shape[1:]), p) if m.numel() == planned.adapter.out_rows else m


@torch.no_grad()
def _merge(state: PatchState, key, module: nn.Module, planned: Planned, p: Placement, strength: float, work) -> None:
    weight, bias = module.weight, getattr(module, "bias", None)
    diff_b = planned.adapter.bias_delta(work)
    if key not in state.backups:
        keep_bias = None if bias is None else bias.detach().to("cpu", copy=True)
        state.backups[key] = (weight.detach().to("cpu", copy=True), keep_bias)
    delta = _target_delta(planned, p, work)
    current = weight.detach().to(work, F32)
    magnitude = _magnitude(planned, p)
    new = current + strength * (dora_weight(current, delta, magnitude) - current if magnitude is not None else delta)
    weight.copy_(new.to(weight.device, weight.dtype))
    if diff_b is not None and bias is not None:
        bias.copy_((bias.float() + strength * _into(_rows(diff_b, p), p).to(bias.device)).to(bias.dtype))


@torch.no_grad()
def _side(state: PatchState, key, module: nn.Module, planned: Planned, p: Placement, strength: float, work) -> None:
    hook = state.hooks.get(key)
    if hook is None:
        hook = state.hooks[key] = SideHook(module)
    conv = _conv_args(module)
    factors = planned.adapter.low_rank()
    if factors is not None:
        down, up, mid = factors
        up = _into(_rows(up.flatten(1) if up.dim() == 4 and conv is None else up, p), p)
        if conv is None:
            down = down.flatten(1)
        else:
            down = down if down.dim() == 4 else down[:, :, None, None]
            up = up if up.dim() == 4 else up[:, :, None, None]
        diff_b = planned.adapter.bias_delta(work) if getattr(module, "bias", None) is not None else None  # as _merge
        cached = _Cached({"down": down, "up": up * (strength * planned.adapter.scale), "mid": mid,
                          "bias": None if diff_b is None else (_into(_rows(diff_b, p), p) * strength).cpu()})

        def term(x: torch.Tensor, out: torch.Tensor, c=cached, conv=conv) -> torch.Tensor:
            t = c.on(x.device, out.dtype)
            y = side_lowrank(x.to(out.dtype), t["down"], t["up"], t["mid"], conv)
            if t["bias"] is None:
                return y
            return y + (t["bias"].view(-1, 1, 1) if conv is not None else t["bias"])
    else:
        delta = _target_delta(planned, p, work)
        magnitude = _magnitude(planned, p)
        if magnitude is not None:
            base = plain_weight(module).to(work)
            delta = dora_weight(base, delta, magnitude) - base
        diff_b = planned.adapter.bias_delta(work)
        cached = _Cached({"delta": (delta * strength).cpu(), "bias": None if diff_b is None else (_into(_rows(diff_b, p), p) * strength).cpu()})

        def term(x: torch.Tensor, out: torch.Tensor, c=cached, conv=conv) -> torch.Tensor:
            t = c.on(x.device, out.dtype)
            return side_dense(x.to(out.dtype), t["delta"], t["bias"], conv)
    hook.terms.append(term)


def _work_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def restore(state: PatchState, components: Mapping[str, nn.Module]) -> None:
    with torch.no_grad():
        for (component, name), (weight, bias) in state.backups.items():
            module = components[component].get_submodule(name)
            module.weight.copy_(weight.to(module.weight.device))
            if bias is not None:
                module.bias.copy_(bias.to(module.bias.device))
    for hook in state.hooks.values():
        hook.handle.remove()
    state.backups.clear()
    state.hooks.clear()
    state.signature = ()


def apply_patch(state: PatchState, components: Mapping[str, nn.Module], patch: Patch) -> tuple[int, int]:
    """Apply one patch on top of the state; returns (merged, side-path) placement counts."""
    work, merged, side = _work_device(), 0, 0
    for planned in patch.planned:
        for p in planned.placements:
            module = components[p.target.component].get_submodule(p.target.module)
            key = (p.target.component, p.target.module)
            if not patch.side and mergeable(module) and key not in state.hooks:
                _merge(state, key, module, planned, p, patch.strength, work)
                merged += 1
            else:
                _side(state, key, module, planned, p, patch.strength, work)
                side += 1
    state.signature = (*state.signature, patch.signature)
    return merged, side


def sync(root: nn.Module, components: Mapping[str, nn.Module], patches: Sequence[Patch], label: str) -> str:
    """Bring `root` to exactly `patches` (in order); returns what was done, for the log."""
    state: PatchState = root.__dict__.get(STATE_ATTR) or PatchState()
    want = tuple(p.signature for p in patches)
    if state.signature == want:
        return "unchanged" if want else "base"
    done = []
    if want[: len(state.signature)] != state.signature:
        restore(state, components)
        done.append("restored the base")
    for patch in patches[len(state.signature):]:
        merged, side = apply_patch(state, components, patch)
        done.append(f"{patch.signature[0][:12]} at {patch.strength:g}: {merged} merged, {side} side path")
    root.__dict__[STATE_ATTR] = state
    text = "; ".join(done)
    log.info("patches on %s: %s", label, text)
    return text
