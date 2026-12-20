"""Step cache (X3): reuse a network's recent work on steps where its input barely changed.

Two methods, both sampler hooks (one `StepCache` node adds the hook `step_cache` to the model descriptor):

- **fbcache** (First Block Cache) on `patches.run_blocks`: every network call runs block 0 of its first block stack and
  compares that block's residual (output minus input) with the one of the last fully computed call, by relative L1
  (sum |r - r_prev| / sum |r_prev|). Under the threshold the remaining blocks of the stack are skipped and the cached residual
  of those blocks is added; every later stack of the same call (FLUX single blocks, Z-Image main layers) adds its own cached
  residual too, so the whole call skips together. Above it every block runs and the residuals are stored. The network's head
  and tail (embedding, final norm, projection) always run.
- **teacache** on the sampler's `model_call` wrapper (any network, the SD 1.5 and SDXL UNets included): an accumulated
  estimate of how much the network's output changed since its last computed call decides whether the whole call is skipped
  and the last output is reused. TeaCache (Liu et al. 2024) maps the relative L1 change of a network's input to the change
  of its output with a polynomial fitted per model on the timestep-modulated input of its first block, which this
  model-call site does not see; the raw input change here is dominated by the noise schedule (on a 30-step karras SDXL run
  every step's input and model time move 10 to 20 %, so an identity map never skipped a call). So the map is measured
  while sampling instead, as EasyCache does (Zhou et al. 2025, "runtime-adaptive caching"): at every computed call that
  follows another, the rate k = (relative change of the output) / (relative change of the input) between the two; a
  later call adds k times its input's relative change to the accumulated estimate, and is skipped while that stays under
  the threshold (so the threshold is the tolerated relative change of the reused output). A `rescale` polynomial in the
  hook's parameters restores TeaCache's fixed map (input plus model-time change, rescaled).
  What is reused depends on the prediction: in the variance-exploding space (SD 1.5, SDXL) the output is carried as its
  denoised estimate x0 and turned back into the model's own prediction for the new input at the new sigma (an eps model
  gets the noise that input implies around that x0; a v model gets the v of the same x0, not the stale v, whose mix of
  noise and image belongs to the old sigma). x0 moves least late in sampling: on a 30-step SDXL run it gave 27.9 dB
  against the uncached picture at 6 skipped calls where reusing the noise estimate gave 25.8. The rate is measured on
  what is kept, so x0's larger relative change also sets the threshold scale (about 0.1 to 0.2 on a UNet). Flow models
  (velocity, constant along a straight path) and networks without a sampling object reuse the output itself.
- **auto**: fbcache when the network runs its blocks through `run_blocks` (seen on the first call), else teacache.

Rules (both methods):

- `threshold` 0 never skips and leaves the result byte-identical to the uncached run; `start_percent` / `end_percent` bound
  the window of sampling progress where a call may be skipped; `max_consecutive_skips` (0: no limit) forces a computed call
  after that many skips in a row; the first call and the last step (every call at or below the schedule's last non-zero
  sigma) are always computed.
- State is kept per batch item: a call's input holds one copy of the latent per conditioning entry (`rows`), so cached
  differences are sliced and stored per entry (and per extra-argument set and per repeat at the same sigma, so guider passes
  and the unconditional skip-layer pass are separate streams) and joined again for the call that reuses them. The CFG sides
  are therefore cached separately, and a change of batching between calls reuses the right slices.
- A stored difference is used only by the step right after it was used: an input of another shape, dtype or device, a
  conditioning entry that was not in the previous step (timestep-scheduled conds) or one that skipped a step, and a new
  network (two-expert hand-off) all start from a computed call.
- Networks whose output differs in shape from their input (input and output channels differ) are never cached by teacache;
  a block stack whose output differs in shape from its input is never skipped by fbcache.
- Joint audio-video inputs (a `PartState`, or tuples or dicts of tensors) decide once for all parts, so both parts skip
  together; the window and the step are read from the main part's schedule.
- The cache draws no random numbers and never touches the cancel check, so seeds and cancelling are unaffected.
- The cached tensors live on the sampling device. They are counted against the device's free memory: when the free memory
  after storing them falls below the reserve (`RESERVE` or twice what the cache holds), the cache is dropped and stays off
  for the run (one log line).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import torch

from graft_core import patches

HOOK = "step_cache"
METHODS = ("auto", "fbcache", "teacache")
DEFAULT_RESCALE = (1.0, 0.0)  # polynomial coefficients, highest power first: the identity (only with an explicit `rescale`)
RESERVE = 512 << 20

stats: list[dict[str, Any]] = []  # one record per finished run (restore), newest last; read by checks and logs


# ---- nested tensors ----------------------------------------------------------------------------------------------


def _parts(value: Any) -> Any:
    """A joint latent (`sampling.state.PartState`) as its dict of parts; anything else as it is."""
    from graft_core.sampling.state import PartState

    return value.dict() if isinstance(value, PartState) else value


def _main(value: Any) -> Any:
    """The main part's sigma or model time of a joint call (each part has its own schedule, the step is shared)."""
    parts = _parts(value)
    return next(iter(parts.values())) if isinstance(parts, dict) else value


def leaves(value: Any) -> list[torch.Tensor] | None:
    """The tensors of a tensor, tuple, list or dict (sorted keys), in order; None when anything else is in it."""
    if torch.is_tensor(value):
        return [value]
    items = None
    value = _parts(value)
    if isinstance(value, (tuple, list)):
        items = list(value)
    elif isinstance(value, dict):
        items = [value[k] for k in sorted(value)]
    if items is None:
        return None
    out: list[torch.Tensor] = []
    for item in items:
        sub = leaves(item)
        if sub is None:
            return None
        out += sub
    return out


def rebuild(like: Any, tensors: list[torch.Tensor]) -> Any:
    """`like` with its tensors replaced by `tensors` (in `leaves` order)."""
    it = iter(tensors)

    def go(v: Any) -> Any:
        if torch.is_tensor(v):
            return next(it)
        d = _parts(v)
        if isinstance(d, dict):
            done = {k: go(d[k]) for k in sorted(d)}
            done = {k: done[k] for k in d}
            return done if d is v else type(v)(done)
        items = [go(x) for x in v]
        return tuple(items) if isinstance(v, tuple) else items

    return go(like)


def signature(tensors: list[torch.Tensor]) -> tuple:
    return tuple((tuple(t.shape), t.dtype, t.device) for t in tensors)


def rel_l1(now: list[torch.Tensor], before: list[torch.Tensor]) -> float:
    """sum |now - before| / sum |before| over all tensors (float32 sums)."""
    num = sum(float((a.float() - b.float()).abs().sum()) for a, b in zip(now, before))
    den = sum(float(b.float().abs().sum()) for b in before)
    return num / max(den, 1e-12)


def rescale(coefficients: tuple[float, ...], x: float) -> float:
    out = 0.0
    for c in coefficients:
        out = out * x + float(c)
    return out


def _extra_sig(extra: Any) -> tuple:
    if not extra:
        return ()
    return tuple(sorted((str(k), repr(v)) for k, v in dict(extra).items() if not torch.is_tensor(v)))


def _free_bytes(device: torch.device) -> int | None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    free, _ = torch.cuda.mem_get_info(device)
    return int(free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))


# ---- state --------------------------------------------------------------------------------------------------------


@dataclass
class Slot:
    """What one unit (an entry's batch slice, or a whole call) keeps at one site (the model call or a block stack)."""

    owner: Any  # the conditioning entries, held so their ids stay unique while the slot lives
    sig: tuple  # shape, dtype and device of the input slice
    step: int  # the step index of its last use
    ref: list[torch.Tensor] | None = None  # teacache: last input; fbcache: block-0 residual of the last computed call
    residual: list[torch.Tensor] | None = None  # fbcache: the difference to add when skipping; teacache: the kept output
    dtypes: tuple = ()
    t: float = 0.0
    acc: float = 0.0
    skips: int = 0
    base: list[torch.Tensor] | None = None  # teacache: the input of the last computed call
    rate: float | None = None  # teacache: output change per input change, measured between the last two computed calls
    eps: bool = False  # teacache: `residual` holds denoised estimates x0 (turned back into the model's prediction when reused)


@dataclass
class Unit:
    key: Any
    owner: Any
    slices: list[torch.Tensor]


@dataclass
class Call:
    """One network call in fbcache (or undecided auto) mode."""

    rows: list[Any]
    keys: list[Any]
    may_skip: bool
    decision: str | None = None  # skip | compute, set by the first block stack
    stacks: int = 0
    occurrence: dict[str, int] = field(default_factory=dict)


def units(rows: list[Any], keys: list[Any], tensors: list[torch.Tensor]) -> list[Unit]:
    """Per-entry slices when every tensor's batch holds one equal share per entry, else one unit for the whole call."""
    n = len(rows)
    if n == 1:
        return [Unit(keys[0], rows[0], list(tensors))]
    if n > 1 and all(t.ndim and t.shape[0] % n == 0 for t in tensors):
        out = []
        for i in range(n):
            out.append(Unit(keys[i], rows[i], [t.narrow(0, i * (t.shape[0] // n), t.shape[0] // n) for t in tensors]))
        return out
    return [Unit(tuple(keys), tuple(rows), list(tensors))]


def joined(parts: list[list[torch.Tensor]]) -> list[torch.Tensor]:
    """Per-unit tensor lists joined along the batch again."""
    if len(parts) == 1:
        return list(parts[0])
    return [torch.cat([p[j] for p in parts], 0) for j in range(len(parts[0]))]


# ---- the hook -----------------------------------------------------------------------------------------------------


_local = threading.local()
_lock = threading.Lock()
_installed = 0


def plain(name: str, hidden: Any, ctx: Any, blocks: list[Any], step: Any) -> Any:
    """`patches.run_blocks`' own loop."""
    for i, block in enumerate(blocks):
        hidden = step(block, hidden, i)
        hidden = patches.point(f"{name}.block.{i}.post", hidden, ctx)
    return hidden


def _dispatch(name: str, hidden: Any, ctx: Any, blocks: list[Any], step: Any) -> Any:
    active = getattr(_local, "active", None)
    if active:
        return active[-1].run_stack(name, hidden, ctx, blocks, step)
    return plain(name, hidden, ctx, blocks, step)


class StepCache:
    """The `step_cache` sampler hook (module docstring); built once per sampler run."""

    def __init__(self, info: Any, params: dict[str, Any]):
        method = str(params.get("method", "auto"))
        if method not in METHODS:
            raise ValueError(f"step cache method must be one of {', '.join(METHODS)}, got {method!r}")
        self.info, self.method = info, method
        self.threshold = max(0.0, float(params.get("threshold", 0.1)))
        self.start, self.end = float(params.get("start_percent", 0.2)), float(params.get("end_percent", 0.9))
        self.max_skips = max(0, int(params.get("max_consecutive_skips", 0)))
        self.coefficients = tuple(float(c) for c in params["rescale"]) if params.get("rescale") is not None else None
        self.estimates: list[float] = []  # teacache: the accumulated estimate of every call that could skip (log line)
        self.mode: str | None = None if method == "auto" else method
        self.slots: dict[Any, Slot] = {}
        self.step = -1
        self._sigma: float | None = None
        self._nth: dict[Any, int] = {}
        self.call: Call | None = None
        self.calls = self.skipped = self.stack_skips = 0
        self.off: str | None = None
        self._net: int | None = None
        self._owned: set[int] = set()
        self._window: tuple[float, float, float] | None = None
        self._logged = 0

    # -- sampler hook interface

    def install(self) -> None:
        global _installed
        net = self.info.network
        if self._net != id(net):
            self._net, self._owned = id(net), {id(m) for m in net.modules()} if isinstance(net, torch.nn.Module) else set()
            self.slots.clear()
        if self._window is None:
            ms, sigmas = self.info.ms, self.info.sigmas
            last = float(sigmas[-2]) if len(sigmas) >= 2 else 0.0
            self._window = (float(ms.percent_to_sigma(self.start)), float(ms.percent_to_sigma(self.end)), last)
        stack = getattr(_local, "active", None)
        if stack is None:
            stack = _local.active = []
        stack.append(self)
        with _lock:
            if _installed == 0:
                patches.set_runner("*", _dispatch)
            _installed += 1

    def restore(self) -> None:
        global _installed
        stack = getattr(_local, "active", None) or []
        if self in stack:
            stack.remove(self)
            with _lock:
                _installed -= 1
                if _installed == 0:
                    patches.set_runner("*", None)
        if self.calls != self._logged:
            self._logged = self.calls
            record = {"method": self.method, "mode": self.mode, "calls": self.calls, "skipped": self.skipped,
                      "stack_skips": self.stack_skips, "off": self.off, "threshold": self.threshold}
            stats.append(record)
            del stats[:-16]
            log = getattr(self.info.ctx, "log", None)
            if log is not None:
                est = ""
                if self.estimates:
                    e = sorted(self.estimates)
                    est = f"; output change estimate per call min {e[0]:.3f}, median {e[len(e) // 2]:.3f}, max {e[-1]:.3f}"
                log.info("step cache (%s -> %s, threshold %g): skipped %d of %d network calls%s%s", self.method, self.mode or "-",
                         self.threshold, self.skipped, self.calls, est, f"; off: {self.off}" if self.off else "")

    def idle(self) -> str | None:
        if self.skipped:
            return None
        return self.off or "no step was close enough to the one before it to be skipped. Raise the threshold, widen its range, or use more steps."

    # -- per call

    def _begin(self, sigma: float, rows: list[Any], extra: Any) -> tuple[list[Any], bool]:
        if self._sigma is None or sigma != self._sigma:
            self.step += 1
            self._sigma = sigma
            self._nth.clear()
            self.slots = {k: s for k, s in self.slots.items() if s.step >= self.step - 1}
        esig = _extra_sig(extra)
        base = (tuple(id(e) for e in rows), esig)
        nth = self._nth[base] = self._nth.get(base, -1) + 1
        keys = [(id(e), esig, nth) for e in rows]
        hi, lo, last = self._window or (float("inf"), 0.0, 0.0)
        may = self.off is None and self.threshold > 0.0 and hi >= sigma > lo and sigma > last * (1.0 + 1e-6) + 1e-9
        return keys, may

    def _fresh(self, key: Any, sig: tuple) -> Slot | None:
        slot = self.slots.get(key)
        if slot is None or slot.sig != sig or slot.step != self.step - 1 or slot.residual is None:
            return None
        return slot

    def _guard(self) -> None:
        """Turn the cache off for the run when what it holds leaves less than the reserve free on the device."""
        free = _free_bytes(torch.device(self.info.device))
        if free is None:
            return
        held = sum(t.numel() * t.element_size() for s in self.slots.values()
                   for t in {id(x): x for x in [*(s.ref or []), *(s.residual or []), *(s.base or [])]}.values())
        if free < max(RESERVE, 2 * held):
            self.slots.clear()
            self.off = f"{held >> 20} MB of cached residuals left {free >> 20} MB free on the device"

    def model_call(self, call: Any, x_in: Any, t: Any, sigma: Any, rows: list[Any], extra: Any) -> Any:
        s = float(_main(sigma))
        keys, may = self._begin(s, rows, extra)
        self.calls += 1
        if "output_head" in (extra or {}) and self.off is None:
            self.off = "the model has its own output head for every step, so no step can reuse another's work"
        if self.off is not None:
            return call(x_in, t, sigma, rows, extra)
        if self.mode == "teacache":
            return self._teacache(call, x_in, t, sigma, rows, extra, keys, may)
        current = Call(rows=list(rows), keys=keys, may_skip=may)
        self.call = current
        try:
            out = call(x_in, t, sigma, rows, extra)
        finally:
            self.call = None
        if current.decision == "skip":
            self.skipped += 1
        if self.mode is None:
            self.mode = "fbcache" if current.stacks else "teacache"
            if self.mode == "teacache":
                self._store_teacache(x_in, t, sigma, out, rows, keys)
        elif self.mode == "fbcache" and not current.stacks and self.off is None:
            self.off = "the network does not run its blocks through run_blocks (use teacache)"
        return out

    # -- teacache

    def _time(self, t: Any) -> float:
        t = _main(t)
        return float(t.float().mean()) if torch.is_tensor(t) else float(t)

    def _ve(self) -> Any:
        """The sampling object when outputs are carried as denoised estimates (variance-exploding space), else None."""
        ms = getattr(self.info, "ms", None)
        if ms is None or not all(callable(getattr(ms, a, None)) for a in ("c_in", "to_x0", "from_x0")):
            return None
        return ms if getattr(getattr(ms, "space", None), "name", "ve") == "ve" else None

    @staticmethod
    def _sig(sigma: Any, like: torch.Tensor) -> torch.Tensor:
        sigma = _main(sigma)
        return (sigma if torch.is_tensor(sigma) else torch.tensor(float(sigma))).to(device=like.device, dtype=torch.float32)

    def _kept(self, outs: list[torch.Tensor], ins: list[torch.Tensor], sigma: Any) -> tuple[list[torch.Tensor], bool]:
        """What a skipped call reuses, and whether it is the denoised estimate x0 (variance-exploding models) rather than
        the output itself."""
        ms = self._ve()
        if ms is None or float(_main(sigma)) <= 0.0:
            return list(outs), False
        kept = []
        for o, xi in zip(outs, ins):
            s = self._sig(sigma, o)
            x = xi.float() / ms.c_in(s)
            kept.append(ms.to_x0(o.float(), x, s))
        return kept, True

    def _reuse(self, slot: Slot, ins: list[torch.Tensor], sigma: Any) -> list[torch.Tensor]:
        """The model's own prediction at `sigma` for the new input from what the slot keeps."""
        kept, dtypes, ms = slot.residual, slot.dtypes, self._ve()
        if not slot.eps or ms is None:
            return [k.to(dt) for k, dt in zip(kept, dtypes)]
        out = []
        for k, xi, dt in zip(kept, ins, dtypes):
            s = self._sig(sigma, k)
            x = xi.float() / ms.c_in(s)
            out.append(ms.from_x0(k, x, s).to(dt))
        return out

    def _estimate(self, slot: Slot, slices: list[torch.Tensor], tv: float) -> float | None:
        """The accumulated output-change estimate if this call is skipped (None: unknown, compute)."""
        if self.coefficients is not None:  # TeaCache's fixed map: input plus model-time change, rescaled
            d = rel_l1(slices, slot.ref) + abs(tv - slot.t) / max(abs(slot.t), 1e-3)
            return slot.acc + rescale(self.coefficients, d)
        if slot.rate is None:
            return None
        return slot.acc + slot.rate * rel_l1(slices, slot.ref)

    def _teacache(self, call: Any, x_in: Any, t: Any, sigma: Any, rows: list[Any], extra: Any, keys: list[Any], may: bool) -> Any:
        tensors = leaves(x_in)
        if tensors is None:
            return call(x_in, t, sigma, rows, extra)
        parts = units(rows, keys, tensors)
        tv = self._time(t)
        skip, plan = may, []
        for u in parts:
            slot = self._fresh((u.key, "model"), signature(u.slices))
            if slot is None or slot.ref is None:
                skip = False
                break
            acc = self._estimate(slot, u.slices, tv)
            if acc is not None and may:
                self.estimates.append(acc)
            if acc is None or acc >= self.threshold or (self.max_skips and slot.skips >= self.max_skips):
                skip = False
                break
            plan.append((u, slot, acc))
        if skip:
            out = []
            for u, slot, acc in plan:
                out.append(self._reuse(slot, u.slices, sigma))
                slot.ref, slot.t, slot.acc, slot.skips, slot.step = list(u.slices), tv, acc, slot.skips + 1, self.step
            self.skipped += 1
            return rebuild(x_in, joined(out))
        out = call(x_in, t, sigma, rows, extra)
        self._store_teacache(x_in, t, sigma, out, rows, keys)
        return out

    def _store_teacache(self, x_in: Any, t: Any, sigma: Any, out: Any, rows: list[Any], keys: list[Any]) -> None:
        tensors, results = leaves(x_in), leaves(out)
        if tensors is None or results is None:
            return
        if [r.shape for r in results] != [x.shape for x in tensors]:
            self.slots.clear()
            self.off = "the network's output differs in shape from its input (input and output channels differ)"
            return
        tv = self._time(t)
        ins, outs = units(rows, keys, tensors), units(rows, keys, results)
        for u, o in zip(ins, outs):
            kept, eps = self._kept(o.slices, u.slices, sigma)
            sig = signature(u.slices)
            prev = self.slots.get((u.key, "model"))
            rate = None
            if prev is not None and prev.sig == sig and prev.base is not None and prev.residual is not None and prev.eps == eps:
                d_in, d_out = rel_l1(u.slices, prev.base), rel_l1(kept, prev.residual)
                rate = d_out / d_in if d_in > 1e-9 else (0.0 if d_out <= 1e-9 else float("inf"))
            self.slots[(u.key, "model")] = Slot(owner=u.owner, sig=sig, step=self.step, ref=list(u.slices),
                                                 residual=kept, dtypes=tuple(r.dtype for r in o.slices), t=tv,
                                                 base=list(u.slices), rate=rate, eps=eps)
        self._guard()

    # -- fbcache

    def _owns(self, block: Any) -> bool:
        return not self._owned or id(block) in self._owned

    def run_stack(self, name: str, hidden: Any, ctx: Any, blocks: list[Any], step: Any) -> Any:
        c = self.call
        if c is None or self.mode == "teacache" or self.off is not None or not blocks or not self._owns(blocks[0]):
            return plain(name, hidden, ctx, blocks, step)
        c.stacks += 1
        occ = c.occurrence[name] = c.occurrence.get(name, -1) + 1
        site = (name, occ)
        tensors = leaves(hidden)
        if c.decision is None:
            return self._first(c, site, name, hidden, tensors, ctx, blocks, step)
        if tensors is None:
            return plain(name, hidden, ctx, blocks, step)
        parts = units(c.rows, c.keys, tensors)
        if c.decision == "skip":
            slots = [self._fresh((u.key, site), signature(u.slices)) for u in parts]
            if all(s is not None for s in slots):
                for s in slots:
                    s.step = self.step
                self.stack_skips += 1
                return rebuild(hidden, [h + r for h, r in zip(tensors, joined([s.residual for s in slots]))])
        out = plain(name, hidden, ctx, blocks, step)
        self._store_stack(c, site, parts, tensors, out, None)
        return out

    def _first(self, c: Call, site: Any, name: str, hidden: Any, tensors: list[torch.Tensor] | None, ctx: Any, blocks: list[Any],
               step: Any) -> Any:
        h = step(blocks[0], hidden, 0)
        h = patches.point(f"{name}.block.0.post", h, ctx)
        after = leaves(h)
        if tensors is None or after is None or signature(after) != signature(tensors):
            c.decision = "compute"
            for i in range(1, len(blocks)):
                h = step(blocks[i], h, i)
                h = patches.point(f"{name}.block.{i}.post", h, ctx)
            return h
        r0 = [b - a for a, b in zip(tensors, after)]
        parts = units(c.rows, c.keys, after)
        r0_parts = units(c.rows, c.keys, r0)
        skip, slots = c.may_skip, []
        for u, r in zip(parts, r0_parts):
            slot = self._fresh((u.key, site), signature(u.slices))
            if (slot is None or slot.ref is None or rel_l1(r.slices, slot.ref) >= self.threshold
                    or (self.max_skips and slot.skips >= self.max_skips)):
                skip = False
                break
            slots.append(slot)
        if skip:
            c.decision = "skip"
            for s in slots:
                s.step, s.skips = self.step, s.skips + 1
            self.stack_skips += 1
            return rebuild(h, [x + r for x, r in zip(after, joined([s.residual for s in slots]))])
        c.decision = "compute"
        out = h
        for i in range(1, len(blocks)):
            out = step(blocks[i], out, i)
            out = patches.point(f"{name}.block.{i}.post", out, ctx)
        self._store_stack(c, site, parts, after, out, r0_parts)
        return out

    def _store_stack(self, c: Call, site: Any, parts: list[Unit], tensors: list[torch.Tensor], out: Any,
                     r0_parts: list[Unit] | None) -> None:
        results = leaves(out)
        if results is None or signature(results) != signature(tensors):
            for u in parts:
                self.slots.pop((u.key, site), None)
            return
        outs = units(c.rows, c.keys, results)
        for i, (u, o) in enumerate(zip(parts, outs)):
            self.slots[(u.key, site)] = Slot(owner=u.owner, sig=signature(u.slices), step=self.step,
                                             ref=None if r0_parts is None else list(r0_parts[i].slices),
                                             residual=[b - a for a, b in zip(u.slices, o.slices)])
        self._guard()


def factory(info: Any, params: dict[str, Any]) -> StepCache | None:
    """The hook for one run (None for method off)."""
    if str(params.get("method", "auto")) == "off":
        return None
    return StepCache(info, params)


__all__ = ["DEFAULT_RESCALE", "HOOK", "METHODS", "StepCache", "factory", "leaves", "rebuild", "stats"]
