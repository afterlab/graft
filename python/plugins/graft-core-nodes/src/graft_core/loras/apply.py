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
  file is never written), resident blocks and the rest are merged once on the device and keep it from run to run. A tensor
  merged in place goes back to its file when it leaves the card (`PatchState.take_back`, which the streamer asks), and
  only the modules whose place changed (`_moved`) are patched again. The factors an arriving block needs stay on the card
  while all of them fit in the streamer's `spare`, in half precision only where the merge computes in it, else in the
  file's type; when they do not fit they leave with their block and come again from page-locked memory.
- **Side path** (fp8 `CastLinear`, GGUF, NF4, QuantLinear and anything else that is not a plain float weight, or on
  request): the weight is never touched; a forward hook adds `s * up(down(x))` (conv analog) for LoRA / LoCon, or
  `x @ dW` with the dense delta for the other kinds, in the module's output dtype. The factors stay on the accelerator after their first use.
  Those of blocks that stream leave it with their block when all of them do not fit beside the call, as the factors above: a LoRA of 8 GB
  on a streamed model otherwise fills the card block by block. All of them leave it with the model (`LEFT_CARD`).
- **Bake** (on request, for a static LoRA set on fp8 / int8 weights): the dequantised weight plus the change is
  quantised again with a recalculated scale (per tensor for fp8 with Q1's scaled-fp8 writer, per row for int8, ConvRot
  rotation kept) and seeded stochastic rounding (one seed per module name), so the patched model runs at the base
  model's speed. All changes of one weight are added up in float32 and the sum is rounded once (`_round`), so neither the
  number of LoRAs nor their order adds noise; a LoRA that joins the set later starts from the original weight again.
  One weight at a time, written in place on the device (a CPU weight gets a new tensor bound), with the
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
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from torch import nn

from graft_core.loras.adapters import F32, dora_weight, side_dense, side_lowrank
from graft_core.loras.mapping import Placement, Planned

log = logging.getLogger("graft.node")
STATE_ATTR = "_graft_patch_state"
LEFT_CARD = "_graft_left_card"  # what the model manager calls when the weights of a module left the accelerator
TAKE_BACK = "_graft_take_back"  # what the streamer asks for the original of a tensor that leaves the card
_ROWS = " rows"  # beside an adapter's tensors: the rows of it a placement takes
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

    def tensor(self, name: str) -> torch.Tensor | None:
        return self.bias if name == "bias" else self.weight if self.buffers is None else self.buffers[name]


Key = tuple[str, str]  # (component, module name)


@dataclass
class PatchState:
    signature: tuple = ()
    plan: tuple | None = None  # the streaming plan the set was applied under (None: not streamed)
    backups: dict[Key, Original] = field(default_factory=dict)
    written: dict[tuple[int, str], Key] = field(default_factory=dict)  # (id of the owner, name) of each tensor that holds a patch
    taken: set[Key] = field(default_factory=set)  # modules of which a written tensor went back to its original since the last sync
    hooks: dict[Key, SideHook] = field(default_factory=dict)
    bakes: dict[Key, list[tuple[Planned, Placement, float]]] = field(default_factory=dict)  # every change of a baked weight, in order
    due: set[Key] = field(default_factory=set)  # those of them whose weight does not hold all its changes yet
    beside: set[Key] = field(default_factory=set)  # bakes on the side path only because their block streams
    terms: dict[Key, list[Callable[[], None]]] = field(default_factory=dict)  # in-place terms of streamed modules
    uploads: dict[int, list[Key]] = field(default_factory=dict)  # streamed block -> its modules with such terms
    caches: dict[Key, list[_Cached]] = field(default_factory=dict)  # every tensor that patches bring to the card
    side: dict[int, list[_Cached]] = field(default_factory=dict)  # streamed block -> those of its modules
    last: int | None = None  # the streamed block that arrived last
    streamer: Any = None
    callback: Callable[[int, Any], None] | None = None

    @property
    def cached(self) -> list[_Cached]:
        return [c for cs in self.caches.values() for c in cs]

    def left_card(self) -> None:
        for c in self.cached:
            c.copies.clear()

    def on_card(self) -> int:
        """Bytes the patches keep on the card beside the model."""
        return sum(c.size() * len(c.copies) for c in self.cached)

    def take_back(self, owner: nn.Module, name: str) -> torch.Tensor | None:
        """The original of a tensor that leaves the card with a patch in it, which is off from then on; None for a tensor without one."""
        key = self.written.pop((id(owner), name), None)
        if key is None:
            return None
        self.taken.add(key)
        return self.backups[key].tensor(name)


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
    """CPU tensors a patch needs on the card, and their copies there: for the side path and streamed uploads."""

    def __init__(self, tensors: Mapping[str, torch.Tensor | None], dtype: torch.dtype | None = torch.float16):
        """`dtype`: what the copies will be in, for their size (None: each tensor keeps its own)."""
        self.cpu, self.copies = dict(tensors), {}
        self._size = sum(v.numel() * (v.element_size() if dtype is None else dtype.itemsize) for v in self.cpu.values() if v is not None)
        self.streamer: Any = None  # set when the copies leave with their block: they come again through its page-locked memory
        self._packed: tuple[torch.dtype | None, Any, dict[str, torch.Tensor | None]] | None = None

    def on(self, device: torch.device, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor | None]:
        """The copies on `device` in `dtype` (None: each tensor keeps its own)."""
        key = (device, dtype)
        if key not in self.copies:
            source, pinned = self._source(dtype)
            self.copies[key] = {k: None if v is None else v.to(device, dtype, copy=True, non_blocking=pinned) for k, v in source.items()}
        return self.copies[key]

    def _source(self, dtype: torch.dtype | None) -> tuple[dict[str, torch.Tensor | None], bool]:
        if self.streamer is None:
            return self.cpu, False
        if self._packed is None or self._packed[0] != dtype:
            self.unpack()
            names = [k for k, v in self.cpu.items() if v is not None]
            packed = self.streamer.pack([self.cpu[k].detach().to(dtype=dtype or self.cpu[k].dtype) for k in names])
            self._packed = (dtype, packed, {**self.cpu, **dict(zip(names, packed.tensors))})
        return self._packed[2], self._packed[1].pinned

    def unpack(self) -> None:
        if self._packed is not None:
            self.streamer.unpack(self._packed[1])
            self._packed = None

    def size(self) -> int:
        """Bytes of one copy."""
        return self._size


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

    def rebase(self, owner: nn.Module, name: str, orig: torch.Tensor) -> None:
        """What streams into `owner.name` is `orig` again. The streamer took the module over with a patch merged into its CPU tensors: they
        are dropped, not written back."""
        old = self.source[(id(owner), name)]
        if hasattr(self.streamer, "rebase"):
            self.streamer.rebase(owner, name, orig)
            for slot, t in self.source.items():
                if t is old:
                    self.source[slot] = orig
        else:
            old.copy_(orig.to(old.device))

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


def _in_half(planned: Planned, p: Placement, dtype: torch.dtype, device: torch.device) -> bool:
    """Whether a weight of `dtype` is patched in its own half precision: a plain LoRA / LoCon in its full rows, on CUDA."""
    a = planned.adapter
    return (device.type == "cuda" and dtype in _HALF and p.rows is None and p.target.into is None
            and a.kind == "lora" and a.dora is None and "lora_mid.weight" not in a.tensors)


def _half_lowrank(planned: Planned, p: Placement, t: torch.Tensor, strength: float) -> torch.Tensor | None:
    """`s * alpha / r * up @ down` in `t`'s fp16 / bf16 on its CUDA device for a plain LoRA / LoCon in its full rows."""
    if not (t.is_cuda and _in_half(planned, p, t.dtype, t.device)):
        return None
    down, up = (x if x.dtype == t.dtype and x.device == t.device else x.to(t.device, F32).to(t.dtype)
                for x in (planned.adapter.tensors["lora_down.weight"], planned.adapter.tensors["lora_up.weight"]))
    return (up.flatten(1) @ down.flatten(1)).mul_(strength * planned.adapter.scale).reshape(t.shape)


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
        _upload_term(state, ctx, key, module, planned, p, strength)
    elif planned.adapter.kind != "bias":
        state.written[(id(module), "weight")] = key
        if ctx.rebind(module, "weight"):
            current = weight.detach().to(ctx.work, F32)
            weight.data = (current + _change(planned, p, current, strength)).to("cpu", weight.dtype)
        else:
            _write(weight.data, planned, p, strength, ctx.work)
    if getattr(module, "bias", None) is not None and "diff_b" in planned.adapter.tensors and not ctx.streamed(module, "bias"):
        state.written[(id(module), "bias")] = key
        _write_bias(module, planned, p, strength, ctx.work, rebind=ctx.rebind(module, "bias"))


def _upload_term(state: PatchState, ctx: _Apply, key: Key, module: nn.Module, planned: Planned, p: Placement, strength: float) -> None:
    """Patch a streamed block's weight (and a streamed bias) in its device slot each time the block arrives."""
    streamer, work, adapter = ctx.streaming.streamer, ctx.work, planned.adapter
    stream_bias = ctx.streamed(module, "bias")
    factors, dtype = None, None
    if adapter.kind != "bias":
        if _in_half(planned, p, module.weight.dtype, getattr(streamer, "device", work)):
            dtype = module.weight.dtype
        # The numbers of the adapter (alpha) and its bias stay on the CPU.
        factors = _Cached({**{n: t for n, t in adapter.tensors.items() if n not in ("alpha", "diff_b")}, _ROWS: p.rows}, dtype)
        state.caches.setdefault(key, []).append(factors)

    def term() -> None:
        if factors is not None:
            weight = module.weight.data
            got = dict(factors.on(weight.device, dtype))
            here = replace(p, rows=got.pop(_ROWS))
            _write(weight, replace(planned, adapter=replace(adapter, tensors={**adapter.tensors, **got})), here, strength, weight.device if weight.is_cuda else work)
        if stream_bias and module.bias is not None:
            _write_bias(module, planned, p, strength, module.bias.device, rebind=False)

    state.terms.setdefault(key, []).append(term)
    keys = state.uploads.setdefault(ctx.streaming.block_of[id(module)], [])
    if key not in keys:
        keys.append(key)
    _on_arrival(state, streamer)


def _on_arrival(state: PatchState, streamer: Any) -> None:
    """Have the streamer say when a block arrived: its weights are patched, and what the block before it needed may leave the card."""
    if state.callback is not None and state.streamer is streamer:
        return
    _off_arrival(state)

    def on_upload(i: int, _block: Any) -> None:
        before, state.last = state.last, i
        spare = getattr(streamer, "spare", None)
        if spare is not None and sum(c.size() for cached in state.side.values() for c in cached) > spare:
            if before is not None and before != i:
                for c in state.side.get(before, ()):
                    c.copies.clear()
            if hasattr(streamer, "pack"):
                for c in state.side.get(i, ()):
                    c.streamer = streamer
        for key in state.uploads.get(i, ()):
            for term in state.terms[key]:
                term()

    state.callback, state.streamer = on_upload, streamer
    streamer.on_upload.append(on_upload)


def _off_arrival(state: PatchState) -> None:
    if state.callback is not None and state.callback in state.streamer.on_upload:
        state.streamer.on_upload.remove(state.callback)
    for c in state.cached:  # a streamer that is gone has let go of its page-locked memory
        c.unpack()
        c.streamer = None
    state.callback = state.streamer = state.last = None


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
    """Note one more change of an fp8 / int8 weight; `_round` writes them all. The bias is not quantised and takes its change at once."""
    owner, names = _bake_slots(module)
    if key not in state.backups:
        state.backups[key] = Original(None, ctx._ref(module, "bias"), {n: ctx._ref(owner, n) for n in names})
    state.bakes.setdefault(key, []).append((planned, p, strength))
    state.due.add(key)
    if getattr(module, "bias", None) is not None and "diff_b" in planned.adapter.tensors and not ctx.streamed(module, "bias"):
        state.written[(id(module), "bias")] = key
        _write_bias(module, planned, p, strength, ctx.work, rebind=ctx.rebind(module, "bias"))


def _unbaked(state: PatchState, key: Key, module: nn.Module, work: torch.device) -> torch.Tensor:
    """The weight without its bakes, in float32 on the work device."""
    owner, names = _bake_slots(module)
    if not any((id(owner), n) in state.written for n in names):
        return plain_weight(module).to(work)
    first = {n: t.to(work) for n, t in state.backups[key].buffers.items()}
    if owner is module:
        return first["weight"].float()
    return type(owner)(owner.spec, owner.shape, {**dict(owner.named_buffers()), **first}).dense(F32)


@torch.no_grad()
def _round(state: PatchState, ctx: _Apply, key, module: nn.Module) -> None:
    """Requantise an fp8 / int8 weight with the sum of its changes baked in (module docstring). One tensor at a time: the
    float32 work copies are those of this weight only, and the originals are references to the file (or streamer source)
    tensors, never device copies."""
    from graft_core.components.quant.formats.float import key_seed, stochastic_downcast
    from graft_core.components.quant.formats.fp8_scaled import quantize_fp8_scaled
    from graft_core.components.quant.formats.int8 import rotate

    name = f"{key[0]}.{key[1]}"
    owner, names = _bake_slots(module)
    new, total = _unbaked(state, key, module, ctx.work), None
    for planned, p, strength in state.bakes[key]:
        reads = planned.adapter.weight_dependent or planned.adapter.dora is not None  # it changes what the ones before it made
        change = _change(planned, p, new if total is None or not reads else new + total, strength)
        total = change if total is None else total.add_(change)
        del change
    new.add_(total)
    del total
    state.written.update({(id(owner), n): key for n in names})
    qw = getattr(module, "qweight", None)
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
    state.due.discard(key)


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
    state.caches.setdefault(key, []).append(cached)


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
def _undo(state: PatchState, components: Mapping[str, nn.Module], key: Key, streaming: Streaming | None) -> None:
    """One module back to its original tensors, its side hook and its terms gone. A tensor that went back by itself is not written again."""
    module = components[key[0]].get_submodule(key[1])
    orig = state.backups.get(key)
    if orig is not None:
        slots = [(module, "bias")]
        slots += [(module, "weight")] if orig.buffers is None else [(_bake_slots(module)[0], n) for n in orig.buffers]
        for owner, name in slots:
            slot = (id(owner), name)
            if slot not in state.written:
                continue
            t, cur = orig.tensor(name), getattr(owner, name)
            source = None if streaming is None else streaming.source.get(slot)
            if source is None or source.data_ptr() == t.data_ptr():
                _put_back(owner, name, t, source is not None)
            else:
                if cur.data_ptr() != source.data_ptr():
                    cur.data.copy_(t.to(cur.device))
                streaming.rebase(owner, name, t)
            del state.written[slot]  # only now: running out of memory above leaves the record for the next try
        del state.backups[key]
    state.bakes.pop(key, None)
    state.due.discard(key)
    hook = state.hooks.pop(key, None)
    if hook is not None:
        hook.handle.remove()
    for c in state.caches.pop(key, ()):
        c.unpack()
    if state.terms.pop(key, None) is not None:
        for keys in state.uploads.values():
            if key in keys:
                keys.remove(key)
    state.beside.discard(key)
    state.taken.discard(key)


def restore(state: PatchState, components: Mapping[str, nn.Module], streaming: Streaming | None = None) -> None:
    """Every patched module back to its original tensors; side hooks and upload callbacks removed."""
    for key in dict.fromkeys([*state.backups, *state.hooks]):
        _undo(state, components, key, streaming)
    _off_arrival(state)
    state.uploads.clear()
    state.side.clear()
    state.signature = ()
    state.plan = None


def _moved(state: PatchState, components: Mapping[str, nn.Module], streaming: Streaming | None) -> set[Key]:
    """The modules whose patches are not on any more, or not the way they belong: a tensor went back to its original, a block streams that
    did not (or the other way round), another streamer runs them, or the streamer took them over with a patch in their CPU tensors."""
    moved = set(state.taken)
    other = streaming is None or state.streamer is not streaming.streamer
    source, streamed = ({}, set()) if streaming is None else (streaming.source, streaming.streamed)
    for key, orig in state.backups.items():
        module = components[key[0]].get_submodule(key[1])
        owner, names = (module, ("weight",)) if orig.buffers is None else _bake_slots(module)
        slots = [(id(owner), n) for n in names]
        if any(s in streamed for s in slots) != (key in state.terms) or (other and key in state.terms):
            moved.add(key)
        elif any(s in source and s in state.written and source[s].data_ptr() != orig.tensor(s[1]).data_ptr() for s in [*slots, (id(module), "bias")]):
            moved.add(key)
    for key in state.beside:
        owner, names = _bake_slots(components[key[0]].get_submodule(key[1]))
        if not any((id(owner), n) in streamed for n in names):
            moved.add(key)
    return moved


def _group(state: PatchState, components: Mapping[str, nn.Module], streaming: Streaming | None) -> None:
    """Which tensors of the patches belong to which streamed block, under the plan as it is now."""
    state.side.clear()
    if streaming is None:
        return _off_arrival(state)
    if state.streamer is not streaming.streamer:
        _off_arrival(state)
    blocks = streaming.streamer.blocks
    for key, caches in state.caches.items():
        block = streaming.block_of.get(id(components[key[0]].get_submodule(key[1])))
        if block is not None and not blocks[block].resident:
            state.side.setdefault(block, []).extend(caches)
    if state.side:
        _on_arrival(state, streaming.streamer)
    streaming.streamer.beside = state.on_card


def _streams(ctx: _Apply, module: nn.Module) -> bool:
    """Whether a bake target's tensors stream through device slots (those take the side path; resident blocks bake)."""
    owner, names = _bake_slots(module)
    return any(ctx.streamed(owner, n) for n in names)


def apply_patch(state: PatchState, components: Mapping[str, nn.Module], patch: Patch, *, streaming: Streaming | None = None,
                files: Mapping[tuple[int, str], torch.Tensor] | None = None, only: set[Key] | None = None) -> tuple[int, int]:
    """Apply one patch on top of the state; returns (merged or baked, side-path) placement counts. Weights that are baked are written
    by `finish`, once all patches of the set are on. `only`: a patch of the set that is
    applied already, again on these modules."""
    ctx = _Apply(streaming, files or {})
    merged, side = 0, 0
    for planned in patch.planned:
        for p in planned.placements:
            key = (p.target.component, p.target.module)
            if only is not None and key not in only:
                continue
            module = components[p.target.component].get_submodule(p.target.module)
            if not patch.side and key not in state.hooks and mergeable(module):
                _merge(state, ctx, key, module, planned, p, patch.strength)
                merged += 1
            elif patch.bake and key not in state.hooks and bakeable(module) and not _streams(ctx, module):
                _bake(state, ctx, key, module, planned, p, patch.strength)
                merged += 1
            else:
                if patch.bake and key not in state.hooks and bakeable(module):
                    state.beside.add(key)
                if key in state.due:  # this term may read the weight
                    _round(state, ctx, key, module)
                _side(state, ctx, key, module, planned, p, patch.strength)
                side += 1
    if only is None:
        state.signature = (*state.signature, patch.signature)
    return merged, side


def finish(state: PatchState, components: Mapping[str, nn.Module], *, streaming: Streaming | None = None,
           files: Mapping[tuple[int, str], torch.Tensor] | None = None) -> None:
    """Write the baked weights that do not hold all their changes yet."""
    ctx = _Apply(streaming, files or {})
    for key in [k for k in state.bakes if k in state.due]:
        _round(state, ctx, key, components[key[0]].get_submodule(key[1]))


def sync(root: nn.Module, components: Mapping[str, nn.Module], patches: Sequence[Patch], label: str, hooks: Any = None, *,
         host_copies: Callable[[nn.Module], Mapping[tuple[int, str], torch.Tensor]]) -> str:
    """Bring `root` to exactly `patches` (in order); returns what was done, for the log. `hooks`: the model manager
    entry's group-offload handle (a `BlockStreamer` when the entry streams); `host_copies`: `ctx.models.host_copies`."""
    state: PatchState = root.__dict__.get(STATE_ATTR) or PatchState()
    streaming = streaming_of(hooks)
    plan = streaming.key if streaming is not None else None
    want = tuple(p.signature for p in patches)
    if state.signature == want and (not want or (state.plan == plan and not state.taken)):
        return "unchanged" if want else "base"
    done = []
    root.__dict__[STATE_ATTR] = state  # recorded before applying, so a failure part-way can still be undone
    root.__dict__[LEFT_CARD] = state.left_card
    root.__dict__[TAKE_BACK] = state.take_back
    files = host_copies(root)
    try:
        if want[: len(state.signature)] != state.signature:
            restore(state, components, streaming)
            done.append("restored the base")
        moved = _moved(state, components, streaming)
        for key in moved:
            _undo(state, components, key, streaming)
        for patch in patches[: len(state.signature)] if moved else ():
            apply_patch(state, components, patch, streaming=streaming, files=files, only=moved)
        if moved:
            done.append(f"{len(moved)} layers again, whose place changed")
        for patch in patches[len(state.signature):]:
            merged, side = apply_patch(state, components, patch, streaming=streaming, files=files)
            done.append(f"{patch.signature[0][:12]} at {patch.strength:g}: {merged} {'baked' if patch.bake else 'merged'}, {side} side path"
                        + (f", {sum(len(v) for v in state.terms.values())} patched per upload" if state.terms else ""))
        finish(state, components, streaming=streaming, files=files)
        _group(state, components, streaming)
    except BaseException:
        # Some modules may be patched (a bake that ran out of memory half-way): a signature no set matches makes
        # the next sync (the out-of-memory retry, say) restore the base before applying, so no layer gets the
        # LoRA twice (baked and again on the side path) and the base can always come back.
        state.signature = (*state.signature, ("partial",))
        raise
    state.plan = plan
    if not done:
        return "unchanged"
    text = "; ".join(done)
    log.info("patches on %s: %s", label, text)
    return text
