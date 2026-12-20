"""Apply and remove patch sets on live modules (node-catalog.md 4.5).

- **Merge** (fp16 / bf16 / fp32 weights): the change is added and written back in the weight's dtype. On a CUDA weight a
  plain LoRA / LoCon is merged in the weight's own fp16 / bf16 (`up @ down` there, added in place); everything else
  (CPU weights, DoRA, the other kinds) is merged in float32. The unpatched weight is kept by reference, never copied
  when it can be avoided: a CPU weight gets a new tensor bound in its place (the original, usually a memory-mapped file
  tensor, stays untouched); a device weight that came from a file remembers that file tensor (the model manager's
  `offload.to_device` record) and restoring copies it back; only a device weight with no file behind it is copied to
  the CPU first. Removing the patch set restores every weight bit-exactly.
- **Streamed models** (the manager's `BlockStreamer`, sequential offload): the weights of blocks that stream are patched
  on the accelerator each time their block arrives (an `on_upload` callback, in the slot the block was copied into; the
  file is never written), resident blocks and the rest are merged once on the device. A changed streaming plan (other
  resident blocks, a new streamer) restores and re-applies, so the patch set is always applied exactly once.
- **Side path** (fp8 `CastLinear`, GGUF, NF4, QuantLinear and anything else that is not a plain float weight, or on
  request): the weight is never touched; a forward hook adds `s * up(down(x))` (conv analog) for LoRA / LoCon, or
  `x @ dW` with the dense delta for the other kinds, in the module's output dtype. The factors stay on the accelerator after their first use.
  Those of blocks that stream leave it with their block when all of them do not fit beside the call (the streamer's `spare`): a LoRA of 8 GB
  on a streamed model otherwise fills the card block by block. All of them leave it with the model (`LEFT_CARD`).
- **Bake** (on request, for a static LoRA set on fp8 / int8 weights): the dequantised weight plus the change is
  quantised again with a recalculated scale (per tensor for fp8 with Q1's scaled-fp8 writer, per row for int8, ConvRot
  rotation kept) and seeded stochastic rounding (one seed per module name), so the patched model runs at the base
  model's speed. One weight at a time, written in place on the device (a CPU weight gets a new tensor bound), with the
  originals kept by reference as for a merge (the file tensor or the streamer's source), so a bake needs no second copy
  of the model on the device. Resident blocks of a streamed model bake too; blocks that stream, and other formats, take
  the side path.

A patch set that fails part-way (out of memory in a bake, say) leaves its applied modules recorded; the next sync
restores the base before it applies anything, so a retry never stacks a side path on a baked layer.

A split source feeding a slice of a fused module (`Target.into`) adds its delta, bias and side term in those rows only.

The applied state lives on the root module (`PatchState`), keyed by the ordered patch signature, so a module
rebuilt by the model manager starts clean, the same patch set is never applied twice, and a longer stack whose
start is already applied only adds the rest. A different set restores the base first.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from graft_core.loras.adapters import F32, dora_weight, side_dense, side_lowrank
from graft_core.loras.mapping import Placement, Planned

log = logging.getLogger("graft.node")
STATE_ATTR = "_graft_patch_state"
LEFT_CARD = "_graft_left_card"  # what the model manager calls when the weights of a module left the accelerator
_MERGEABLE = (torch.float16, torch.bfloat16, torch.float32)
_HALF = (torch.float16, torch.bfloat16)


@dataclass
class Patch:
    """One file's planned adapters with a strength; `side` forces the side path, `bake` requantises fp8 / int8."""

    signature: tuple
    planned: Sequence[Planned]
    strength: float
    side: bool = False
    bake: bool = False


@dataclass
class Original:
    """The unpatched tensors of one module: references where possible (module docstring)."""

    weight: torch.Tensor | None
    bias: torch.Tensor | None
    buffers: dict[str, torch.Tensor] | None = None  # bake: the quantised buffers that were replaced


@dataclass
class PatchState:
    signature: tuple = ()
    plan: tuple | None = None  # the streaming plan the set was applied under (None: not streamed)
    backups: dict[tuple[str, str], Original] = field(default_factory=dict)
    hooks: dict[tuple[str, str], SideHook] = field(default_factory=dict)
    uploads: dict[int, list[Callable[[], None]]] = field(default_factory=dict)  # streamed block -> in-place terms
    side: dict[int, list[_Cached]] = field(default_factory=dict)  # streamed block -> its side paths' tensors
    last: int | None = None  # the streamed block that arrived last
    cached: list[_Cached] = field(default_factory=list)  # every side path's tensors

    def left_card(self) -> None:
        for c in self.cached:
            c.copies.clear()
    streamer: Any = None
    callback: Callable[[int, Any], None] | None = None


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
    """Adapter tensors cast once per (device, dtype) for the side path and streamed uploads."""

    def __init__(self, tensors: Mapping[str, torch.Tensor | None]):
        self.cpu, self.copies = dict(tensors), {}

    def on(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor | None]:
        key = (device, dtype)
        if key not in self.copies:
            self.copies[key] = {k: None if v is None else v.to(device, dtype) for k, v in self.cpu.items()}
        return self.copies[key]

    def size(self) -> int:
        """Bytes of one copy in half precision."""
        return 2 * sum(v.numel() for v in self.cpu.values() if v is not None)


class Streaming:
    """What the patch code needs from the manager's `BlockStreamer`: which tensors stream (patched per upload), the
    CPU tensor each managed tensor came from, and the plan key."""

    def __init__(self, streamer: Any):
        self.streamer = streamer
        self.block_of: dict[int, int] = {}
        self.streamed: set[tuple[int, str]] = set()
        self.source: dict[tuple[int, str], torch.Tensor] = {}
        for b in streamer.blocks:
            for sub in b.module.modules():
                self.block_of[id(sub)] = b.index
            for ref, cpu in b.refs:
                key = (id(ref.owner), ref.name)
                self.source.setdefault(key, cpu)
                if not b.resident:
                    self.streamed.add(key)
        for held in getattr(streamer, "_rest", ()) or ():
            self.source.setdefault((id(held.ref.owner), held.ref.name), held.cpu)

    @property
    def key(self) -> tuple:
        return (id(self.streamer), tuple(bool(b.resident) for b in self.streamer.blocks))


def streaming_of(hooks: Any) -> Streaming | None:
    """A `Streaming` view of an entry's group-offload handle when it is a `BlockStreamer` (has `on_upload`)."""
    if hooks is None or not hasattr(hooks, "on_upload") or not hasattr(hooks, "blocks"):
        return None
    return Streaming(hooks)


def _conv_args(module: nn.Module) -> dict | None:
    if isinstance(module, nn.Conv2d):
        return {"stride": module.stride, "padding": module.padding, "dilation": module.dilation}
    return None


def mergeable(module: nn.Module) -> bool:
    w = getattr(module, "weight", None)
    return (isinstance(w, torch.Tensor) and type(w) in (torch.Tensor, nn.Parameter) and w.dtype in _MERGEABLE
            and getattr(w, "quant_type", None) is None and getattr(module, "compute_dtype", w.dtype) == w.dtype)


def bakeable(module: nn.Module) -> bool:
    """fp8 (plain cast or per-tensor scaled) and per-row int8 weights can be requantised with a patch baked in."""
    qw = getattr(module, "qweight", None)
    if qw is not None:
        return getattr(qw, "fmt", None) in ("fp8_scaled", "int8_rowwise")
    w = getattr(module, "weight", None)
    return isinstance(w, torch.Tensor) and w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and hasattr(module, "compute_dtype")


def plain_weight(module: nn.Module) -> torch.Tensor:
    """The module's weight as float32, dequantising GGUF / NF4 / QuantLinear storage when needed."""
    from graft_core.loading.gguf import dequantize, is_quantized

    qw = getattr(module, "qweight", None)
    if qw is not None and hasattr(qw, "dense"):
        return qw.dense(F32)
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


def _change(planned: Planned, p: Placement, current: torch.Tensor, strength: float) -> torch.Tensor:
    """The float32 change of `current` (float32, on the work device) at `strength`."""
    a = planned.adapter
    if a.kind == "bias":
        return torch.zeros_like(current)
    if a.weight_dependent:
        return a.weight_delta(current, strength)
    delta = _target_delta(planned, p, current.device)
    magnitude = _magnitude(planned, p)
    if magnitude is not None:
        return strength * (dora_weight(current, delta, magnitude) - current)
    return strength * delta


def _half_lowrank(planned: Planned, p: Placement, t: torch.Tensor, strength: float) -> torch.Tensor | None:
    """`s * alpha / r * up @ down` in `t`'s fp16 / bf16 on its CUDA device for a plain LoRA / LoCon in its full rows."""
    if not (t.is_cuda and t.dtype in _HALF) or p.rows is not None or p.target.into is not None:
        return None
    factors = planned.adapter.low_rank(t.device)
    if factors is None or factors[2] is not None:
        return None
    down, up, _ = factors
    d = (up.flatten(1).to(t.dtype) @ down.flatten(1).to(t.dtype)) * (strength * planned.adapter.scale)
    return d.reshape(t.shape)


@torch.no_grad()
def _write(t: torch.Tensor, planned: Planned, p: Placement, strength: float, work) -> None:
    """Patch tensor `t` in place (a device weight, a resident block's view, a streamed block's slot)."""
    half = _half_lowrank(planned, p, t, strength)
    if half is not None:
        t.add_(half)
        return
    current = t.detach().to(work, F32)
    t.copy_((current + _change(planned, p, current, strength)).to(t.device, t.dtype))


@torch.no_grad()
def _write_bias(module: nn.Module, planned: Planned, p: Placement, strength: float, work, *, rebind: bool) -> None:
    bias, diff_b = getattr(module, "bias", None), planned.adapter.bias_delta(work)
    if diff_b is None or bias is None:
        return
    new = (bias.float().to(work) + strength * _into(_rows(diff_b, p), p).to(work)).to(bias.device, bias.dtype)
    if rebind:
        bias.data = new
    else:
        bias.copy_(new)


class _Apply:
    """One sync's context: the work device, the streaming view and the CPU tensors that device weights were copied from
    (`ctx.models.host_copies`)."""

    def __init__(self, streaming: Streaming | None, files: Mapping[tuple[int, str], torch.Tensor]):
        self.work = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.streaming = streaming
        self.files = files

    def original(self, state: PatchState, key, module: nn.Module) -> Original:
        """Record (once) where the module's unpatched weight and bias live."""
        got = state.backups.get(key)
        if got is not None:
            return got
        got = Original(self._ref(module, "weight"), self._ref(module, "bias"))
        state.backups[key] = got
        return got

    def _ref(self, module: nn.Module, name: str) -> torch.Tensor | None:
        t = getattr(module, name, None)
        if not isinstance(t, torch.Tensor):
            return None
        slot = (id(module), name)
        if self.streaming is not None and slot in self.streaming.source:
            return self.streaming.source[slot]
        if t.device.type == "cpu":
            return t.data  # merged by binding a new tensor: this one is never written
        if slot in self.files:
            return self.files[slot]
        return t.detach().to("cpu", copy=True)

    def managed(self, module: nn.Module, name: str) -> bool:
        return self.streaming is not None and (id(module), name) in self.streaming.source

    def rebind(self, module: nn.Module, name: str) -> bool:
        """Patch `module.name` by binding a new tensor: a CPU tensor the streamer does not manage, or one that is the
        streamer's source itself (a small "rest" tensor placed on a CPU onload without a copy)."""
        t = getattr(module, name)
        if t.device.type != "cpu":
            return False
        if not self.managed(module, name):
            return True
        return self.streaming.source[(id(module), name)].data_ptr() == t.data_ptr()

    def streamed(self, module: nn.Module, name: str) -> bool:
        return self.streaming is not None and (id(module), name) in self.streaming.streamed


@torch.no_grad()
def _merge(state: PatchState, ctx: _Apply, key, module: nn.Module, planned: Planned, p: Placement, strength: float) -> None:
    ctx.original(state, key, module)
    weight = module.weight
    if ctx.streamed(module, "weight"):
        _upload_term(state, ctx, module, planned, p, strength)
    elif planned.adapter.kind != "bias":
        if ctx.rebind(module, "weight"):
            current = weight.detach().to(ctx.work, F32)
            weight.data = (current + _change(planned, p, current, strength)).to("cpu", weight.dtype)
        else:
            _write(weight.data, planned, p, strength, ctx.work)
    if getattr(module, "bias", None) is not None and not ctx.streamed(module, "bias"):
        _write_bias(module, planned, p, strength, ctx.work, rebind=ctx.rebind(module, "bias"))


def _upload_term(state: PatchState, ctx: _Apply, module: nn.Module, planned: Planned, p: Placement, strength: float) -> None:
    """Patch a streamed block's weight (and a streamed bias) in its device slot each time the block arrives."""
    index = ctx.streaming.block_of[id(module)]
    work = ctx.work
    stream_bias = ctx.streamed(module, "bias")

    def term(module=module, planned=planned, p=p, strength=strength) -> None:
        if planned.adapter.kind != "bias":
            _write(module.weight.data, planned, p, strength, module.weight.device if module.weight.is_cuda else work)
        if stream_bias and module.bias is not None:
            _write_bias(module, planned, p, strength, module.bias.device, rebind=False)

    state.uploads.setdefault(index, []).append(term)
    _on_arrival(state, ctx.streaming.streamer)


def _on_arrival(state: PatchState, streamer: Any) -> None:
    """Have the streamer say when a block arrived: its weights are patched, and the side path of the block before it may leave the card."""
    if state.callback is not None:
        return

    def on_upload(i: int, _block: Any) -> None:
        before, state.last = state.last, i
        if before is not None and before != i:
            spare = getattr(streamer, "spare", None)
            if spare is not None and sum(c.size() for cached in state.side.values() for c in cached) > spare:
                for c in state.side.get(before, ()):
                    c.copies.clear()
        for fn in state.uploads.get(i, ()):
            fn()

    state.callback, state.streamer = on_upload, streamer
    streamer.on_upload.append(on_upload)


def _bake_slots(module: nn.Module) -> tuple[nn.Module, tuple[str, ...]]:
    """The owner and names of the tensors a bake rewrites: the fp8 weight, or a QuantWeight's weight and scale."""
    qw = getattr(module, "qweight", None)
    return (module, ("weight",)) if qw is None else (qw, ("weight", "weight_scale"))


def _bind(owner: nn.Module, name: str, t: torch.Tensor) -> None:
    if name in owner._parameters:
        owner._parameters[name].data = t
    else:
        owner._buffers[name] = t


@torch.no_grad()
def _store(ctx: _Apply, owner: nn.Module, name: str, new: torch.Tensor) -> None:
    """Write a baked tensor: a CPU tensor the streamer does not manage gets a new tensor bound (a memory-mapped file
    tensor is never written); a device tensor (or a resident block's view) is overwritten in place, so the bake never
    holds a second copy of the weight on the device."""
    cur = getattr(owner, name)
    if ctx.rebind(owner, name):
        _bind(owner, name, new.to("cpu", cur.dtype))
    else:
        cur.copy_(new.reshape(cur.shape))


@torch.no_grad()
def _bake(state: PatchState, ctx: _Apply, key, module: nn.Module, planned: Planned, p: Placement, strength: float) -> None:
    """Requantise an fp8 / int8 weight with the change baked in (module docstring). One tensor at a time: the float32
    work copies are those of this weight only, and the originals are references to the file (or streamer source)
    tensors, never device copies."""
    from graft_core.components.quant.formats.float import key_seed, stochastic_downcast
    from graft_core.components.quant.formats.fp8_scaled import quantize_fp8_scaled
    from graft_core.components.quant.formats.int8 import rotate

    name = f"{key[0]}.{key[1]}"
    owner, names = _bake_slots(module)
    if key not in state.backups:
        state.backups[key] = Original(None, ctx._ref(module, "bias"), {n: ctx._ref(owner, n) for n in names})
    qw = getattr(module, "qweight", None)
    new = plain_weight(module).to(ctx.work)
    new.add_(_change(planned, p, new, strength))
    if qw is None:  # plain fp8 cast weight: stochastic rounding, no scale to recalculate
        q = stochastic_downcast(new, module.weight.dtype, key=name)
        del new
        _store(ctx, module, "weight", q)
    elif qw.fmt == "fp8_scaled":
        q, scale = quantize_fp8_scaled(new, dtype=qw.weight.dtype, stochastic=True, key=name)
        del new
        _store(ctx, qw, "weight", q)
        _store(ctx, qw, "weight_scale", scale.reshape(qw.weight_scale.shape).to(qw.weight_scale.dtype))
    else:  # int8 per row, ConvRot rotation kept
        w = rotate(new, qw.convrot) if qw.convrot else new
        del new
        scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(torch.finfo(F32).tiny)
        gen = torch.Generator(device=w.device).manual_seed(key_seed(name))
        q = torch.rand(w.shape, generator=gen, device=w.device, dtype=F32)
        q.add_(w.div_(scale)).floor_().clamp_(-127, 127)
        del w
        _store(ctx, qw, "weight", q.to(torch.int8))
        _store(ctx, qw, "weight_scale", scale.reshape(qw.weight_scale.shape).to(qw.weight_scale.dtype))
    if getattr(module, "bias", None) is not None and not ctx.streamed(module, "bias"):
        _write_bias(module, planned, p, strength, ctx.work, rebind=ctx.rebind(module, "bias"))


@torch.no_grad()
def _side(state: PatchState, ctx: _Apply, key, module: nn.Module, planned: Planned, p: Placement, strength: float) -> None:
    work = ctx.work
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
        base = plain_weight(module).to(work) if (planned.adapter.weight_dependent or planned.adapter.dora is not None) else None
        if planned.adapter.kind == "bias":
            delta = torch.zeros(p.target.shape, dtype=F32, device=work)
        elif base is not None:
            delta = _change(planned, p, base, strength)
        else:
            delta = _target_delta(planned, p, work) * strength
        diff_b = planned.adapter.bias_delta(work)
        cached = _Cached({"delta": delta.cpu(), "bias": None if diff_b is None else (_into(_rows(diff_b, p), p) * strength).cpu()})

        def term(x: torch.Tensor, out: torch.Tensor, c=cached, conv=conv) -> torch.Tensor:
            t = c.on(x.device, out.dtype)
            return side_dense(x.to(out.dtype), t["delta"], t["bias"], conv)
    hook.terms.append(term)
    state.cached.append(cached)
    block = None if ctx.streaming is None else ctx.streaming.block_of.get(id(module))
    if block is not None and not ctx.streaming.streamer.blocks[block].resident:
        state.side.setdefault(block, []).append(cached)
        _on_arrival(state, ctx.streaming.streamer)


def _work_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


@torch.no_grad()
def _put_back(module: nn.Module, name: str, orig: torch.Tensor, managed: bool) -> None:
    cur = getattr(module, name)
    if cur.data_ptr() == orig.data_ptr() and cur.device == orig.device:
        return
    if cur.device.type == "cpu" and not managed:
        cur.data = orig
    else:
        cur.data.copy_(orig.to(cur.device))


@torch.no_grad()
def _fix_source(streaming: Streaming | None, module: nn.Module, name: str, orig: torch.Tensor) -> None:
    """A streamer's CPU source of a resident block may still hold patched values (it took over tensors merged before
    the module streamed): give it the original values too, so demotion and the next backup see the base."""
    if streaming is None:
        return
    src = streaming.source.get((id(module), name))
    if src is None or src.data_ptr() == orig.data_ptr() or src.data_ptr() == getattr(module, name).data_ptr():
        return
    if not torch.equal(src, orig.to(src.device)):
        src.copy_(orig.to(src.device))


def restore(state: PatchState, components: Mapping[str, nn.Module], streaming: Streaming | None = None) -> None:
    """Every patched module back to its original tensors; side hooks and upload callbacks removed."""
    managed = (lambda m, n: (id(m), n) in streaming.source) if streaming is not None else (lambda m, n: False)  # noqa: E731
    with torch.no_grad():
        for (component, name), orig in state.backups.items():
            module = components[component].get_submodule(name)
            if orig.buffers is not None:  # bake: the rewritten fp8 / int8 tensors back, in place on the device
                owner, _names = _bake_slots(module)
                for buf, t in orig.buffers.items():
                    _put_back(owner, buf, t, managed(owner, buf))
                    _fix_source(streaming, owner, buf, t)
            elif orig.weight is not None:
                _put_back(module, "weight", orig.weight, managed(module, "weight"))
                _fix_source(streaming, module, "weight", orig.weight)
            if orig.bias is not None and getattr(module, "bias", None) is not None:
                _put_back(module, "bias", orig.bias, managed(module, "bias"))
                _fix_source(streaming, module, "bias", orig.bias)
    for hook in state.hooks.values():
        hook.handle.remove()
    if state.callback is not None and state.streamer is not None:
        try:
            state.streamer.on_upload.remove(state.callback)
        except ValueError:
            pass
    state.backups.clear()
    state.hooks.clear()
    state.uploads.clear()
    state.side.clear()
    state.cached.clear()
    state.callback = state.streamer = state.last = None
    state.signature = ()
    state.plan = None


def _streams(ctx: _Apply, module: nn.Module) -> bool:
    """Whether a bake target's tensors stream through device slots (those take the side path; resident blocks bake)."""
    owner, names = _bake_slots(module)
    return any(ctx.streamed(owner, n) for n in names)


def apply_patch(state: PatchState, components: Mapping[str, nn.Module], patch: Patch, *, streaming: Streaming | None = None,
                files: Mapping[tuple[int, str], torch.Tensor] | None = None) -> tuple[int, int]:
    """Apply one patch on top of the state; returns (merged or baked, side-path) placement counts."""
    ctx = _Apply(streaming, files or {})
    merged, side = 0, 0
    for planned in patch.planned:
        for p in planned.placements:
            module = components[p.target.component].get_submodule(p.target.module)
            key = (p.target.component, p.target.module)
            if not patch.side and key not in state.hooks and mergeable(module):
                _merge(state, ctx, key, module, planned, p, patch.strength)
                merged += 1
            elif patch.bake and key not in state.hooks and bakeable(module) and not _streams(ctx, module):
                _bake(state, ctx, key, module, planned, p, patch.strength)
                merged += 1
            else:
                _side(state, ctx, key, module, planned, p, patch.strength)
                side += 1
    state.signature = (*state.signature, patch.signature)
    state.plan = streaming.key if streaming is not None else None
    return merged, side


def sync(root: nn.Module, components: Mapping[str, nn.Module], patches: Sequence[Patch], label: str, hooks: Any = None, *,
         host_copies: Callable[[nn.Module], Mapping[tuple[int, str], torch.Tensor]]) -> str:
    """Bring `root` to exactly `patches` (in order); returns what was done, for the log. `hooks`: the model manager
    entry's group-offload handle (a `BlockStreamer` when the entry streams); `host_copies`: `ctx.models.host_copies`."""
    state: PatchState = root.__dict__.get(STATE_ATTR) or PatchState()
    streaming = streaming_of(hooks)
    plan = streaming.key if streaming is not None else None
    want = tuple(p.signature for p in patches)
    if state.signature == want and (not want or state.plan == plan):
        return "unchanged" if want else "base"
    done = []
    if want[: len(state.signature)] != state.signature or (state.signature and state.plan != plan):
        restore(state, components, streaming)
        done.append("restored the base")
    root.__dict__[STATE_ATTR] = state  # recorded before applying, so a failure part-way can still be undone
    root.__dict__[LEFT_CARD] = state.left_card
    for patch in patches[len(state.signature):]:
        try:
            merged, side = apply_patch(state, components, patch, streaming=streaming, files=host_copies(root))
        except BaseException:
            # Some modules may be patched (a bake that ran out of memory half-way): a signature no set matches makes
            # the next sync (the out-of-memory retry, say) restore the base before applying, so no layer gets the
            # LoRA twice (baked and again on the side path) and the base can always come back.
            state.signature = (*state.signature, ("partial",))
            raise
        done.append(f"{patch.signature[0][:12]} at {patch.strength:g}: {merged} {'baked' if patch.bake else 'merged'}, {side} side path"
                    + (f", {sum(len(v) for v in state.uploads.values())} patched per upload" if state.uploads else ""))
    root.__dict__[STATE_ATTR] = state
    text = "; ".join(done)
    log.info("patches on %s: %s", label, text)
    return text
