"""Mixture-of-experts weights.

- `QuantExperts`: 3-D weights `[num_experts, out, in]` as one QuantWeight per expert (unpacked to bf16 per call).
- `RoutedExperts`: the experts of a language model that writes text (Qwen4), in place of transformers' `<Family>TextExperts`. Same
  arithmetic: every token through its chosen experts (gate, up, the activation between, down), weighted by the router and summed. One token
  goes through the experts it chose; a part of many tokens is grouped by expert, each chosen expert once over its tokens. The weights are
  the file's: plain tensors (moved with the model) or GGUF blocks, which stay in host memory (`host`, views of the file's mapping, or pinned
  copies) and are put in the form of torch's 4-bit kernel (`formats.int4`) in a cache on the card: `slots` experts per layer, the most
  used kept. A chosen expert that is not there is copied in on a side stream while the others compute. The cache is a buffer of the module,
  so the model manager counts it as the model's memory; moving the model off the card drops it (the host copies stay)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.quant.spec import QuantBuffers, QuantSpec


class QuantExperts(nn.Module):
    def __init__(self, experts: Sequence[QuantBuffers], compute_dtype: torch.dtype):
        super().__init__()
        self.experts = nn.ModuleList(experts)
        self.compute_dtype = compute_dtype
        n, k = experts[0].shape
        self.shape = (len(experts), n, k)

    def dense(self, expert: int, dtype: torch.dtype | None = None, device: Any = None) -> torch.Tensor:
        return self.experts[expert].dense(dtype or self.compute_dtype, device)

    def dense_all(self, dtype: torch.dtype | None = None, device: Any = None) -> torch.Tensor:
        return torch.stack([self.dense(i, dtype, device) for i in range(len(self.experts))])

    def forward(self, x: torch.Tensor, expert: int) -> torch.Tensor:
        return F.linear(x.to(self.compute_dtype), self.dense(expert, device=x.device))

    @classmethod
    def from_stacked(cls, weight_cls: type[QuantBuffers], spec: QuantSpec, tensors: Mapping[str, torch.Tensor],
                     shape: tuple[int, int, int], compute_dtype: torch.dtype) -> QuantExperts:
        """Split stacked component tensors (leading dimension = experts; per-tensor scalars shared) into experts."""
        e, n, k = shape
        parts = []
        for i in range(e):
            own = {s: (t[i] if t.dim() and t.shape[0] == e else t) for s, t in tensors.items()}
            parts.append(weight_cls(spec, (n, k), own))
        return cls(parts, compute_dtype)


MATRICES = ("gate", "up", "down")
MAKING = 8  # experts put in kernel form at once when the cache is made


class _Blocks:
    """One matrix of every expert as GGUF blocks `[experts, rows, bytes]` in host memory, and its kernel form's sizes."""

    def __init__(self, raw: Any):
        import gguf

        from graft_core.components.quant.formats.int4 import GROUP, PACKABLE, SMALL, TILE, WIDE

        self.kind = raw.quant_type.name
        self.block, self.size = gguf.GGML_QUANT_SIZES[raw.quant_type]
        self.raw = (raw.as_tensor() if hasattr(raw, "as_tensor") else raw).view(torch.uint8)  # a view of the file's mapping
        experts, self.n, nbytes = self.raw.shape
        self.k = nbytes // self.size * self.block
        if self.kind in PACKABLE:
            self.spec = QuantSpec("int4", group_size=GROUP, bits=4, source="gguf")
        else:
            group = GROUP if self.k % WIDE or self.n * self.k < SMALL else WIDE
            self.spec = QuantSpec("int4x2", group_size=group, bits=8, source="gguf")
        wide = self.k * self.spec.bits // 4
        self.weight_shape = (-(-self.n // TILE), wide // GROUP, GROUP, 1)
        self.qparams_shape = (wide // self.spec.group_size, self.weight_shape[0] * TILE, 2)
        self.pinned: dict[int, torch.Tensor] = {}

    def host(self, expert: int) -> torch.Tensor:
        return self.pinned.get(expert, self.raw[expert])

    def dense(self, expert: int, dtype: torch.dtype) -> torch.Tensor:
        from graft_core.components.quant import ggml

        return ggml.dequantize_tensor(self.host(expert), self.kind, self.block, self.size, (self.n, self.k), dtype)

    def kernel(self, raw: torch.Tensor, device: torch.device) -> Any:
        """Rows of one or more experts `[rows, bytes]` (on `device`) in kernel form."""
        from graft_core.components.quant.formats.int4 import Int4Weight

        return Int4Weight.from_ggml(raw, self.kind, self.block, self.size, device=device, work=device)

    def slot_bytes(self) -> int:
        import math

        return 4 * math.prod(self.weight_shape) + 2 * math.prod(self.qparams_shape)


class RoutedExperts(nn.Module):
    """`forward(hidden [T, H], top_k_index [T, k], top_k_weights [T, k]) -> [T, H]`, as transformers' experts module."""

    def __init__(self, matrices: Mapping[str, Any], act: str, compute_dtype: torch.dtype):
        """`matrices`: `gate`, `up` `[experts, width, hidden]` and `down` `[experts, hidden, width]`, plain tensors or GGUF blocks."""
        super().__init__()
        from transformers.activations import ACT2FN

        self.act = ACT2FN[act]
        self.compute_dtype = compute_dtype
        self.blocks = all(getattr(matrices[m], "quant_type", None) is not None for m in MATRICES)
        down = matrices["down"]
        self.num_experts = int(down.shape[0])
        if self.blocks:
            self.host = {m: _Blocks(matrices[m]) for m in MATRICES}  # not registered: stays in host memory
            for m in MATRICES:
                self.register_buffer(f"{m}_weight", torch.empty(0, dtype=torch.int32), persistent=False)
                self.register_buffer(f"{m}_qparams", torch.empty(0, dtype=torch.bfloat16), persistent=False)
        else:
            for m in MATRICES:
                self.register_buffer(m, matrices[m].to(compute_dtype), persistent=False)
        self.slots = self.num_experts  # experts per layer the cache holds once the model is on the card (see `set_slots`)
        self.uses = [0] * self.num_experts  # tokens each expert took, so the cache keeps the most used
        self.misses = 0  # experts copied to the card since the cache was made
        self._reset()

    def _reset(self) -> None:
        self.where: dict[int, int] = {}  # expert -> slot
        self.owner: list[int] = []  # slot -> expert, -1 free
        self._views: dict[str, list[Any]] = {}
        self._stream: Any = None

    # -- the cache --

    def slot_bytes(self) -> int:
        """Card bytes one expert takes in the cache."""
        return sum(self.host[m].slot_bytes() for m in MATRICES) if self.blocks else 0

    def set_slots(self, slots: int) -> None:
        """How many experts the cache holds (at least as many as a token chooses); a cache of another size is made again when it is used."""
        self.slots = max(1, min(self.num_experts, int(slots)))
        if self.blocks and self.owner and len(self.owner) != self.slots:
            self._drop()

    def ready(self, device: torch.device) -> None:
        """Make the cache on `device` now, with the experts used most so far (else with the first use)."""
        if self.blocks and device.type == "cuda" and not self.owner:
            self._make(device)

    def work_bytes(self) -> int:
        """Card bytes that making the cache takes beside it: the blocks of `MAKING` experts and their codes while they are put in kernel form."""
        if not self.blocks:
            return 0
        return MAKING * sum(b.raw[0].numel() + 6 * b.n * b.k for b in self.host.values())

    def expert_bytes(self) -> int:
        """Host bytes of one expert's blocks."""
        return sum(self.host[m].raw[0].numel() for m in MATRICES) if self.blocks else 0

    def _drop(self) -> None:
        for m in MATRICES:
            setattr(self, f"{m}_weight", torch.empty(0, dtype=torch.int32))
            setattr(self, f"{m}_qparams", torch.empty(0, dtype=torch.bfloat16))
        self._reset()

    def _apply(self, fn: Any, recurse: bool = True) -> nn.Module:
        if self.blocks:
            probe = fn(torch.empty(0))
            if probe.device.type != "cuda" or (self.owner and self.gate_weight.device != probe.device):
                self._drop()  # off the card: the cache goes, the host copies stay
                return self
        return super()._apply(fn, recurse)

    def pin(self, experts: Sequence[int]) -> int:
        """Copy the blocks of `experts` to pinned host memory, from where the card reads them on its own; the bytes."""
        done = 0
        for m in MATRICES:
            b = self.host[m]
            for e in experts:
                if e not in b.pinned:
                    b.pinned[e] = b.raw[e].pin_memory()
                    done += b.pinned[e].numel()
        return done

    def unpinned(self) -> list[int]:
        """The experts the cache does not hold, the least used first."""
        held = set(self.where)
        return sorted((e for e in range(self.num_experts) if e not in held), key=lambda e: self.uses[e])

    def _make(self, device: torch.device) -> None:
        """The cache on `device`, filled with the most used experts, a layer's worth at once."""
        order = sorted(range(self.num_experts), key=lambda e: -self.uses[e])[: self.slots]
        for m in MATRICES:
            b = self.host[m]
            weight = torch.empty((self.slots, *b.weight_shape), dtype=torch.int32, device=device)
            qparams = torch.empty((self.slots, *b.qparams_shape), dtype=torch.bfloat16, device=device)
            for lo in range(0, len(order), MAKING):
                chosen = order[lo:lo + MAKING]
                raw = torch.stack([b.host(e) for e in chosen]).to(device, non_blocking=True)
                w = b.kernel(raw.reshape(-1, raw.shape[-1]), device)
                weight[lo:lo + len(chosen)] = w.weight.view(len(chosen), *b.weight_shape)
                q = w.qparams.view(b.qparams_shape[0], len(chosen), b.qparams_shape[1], 2)
                qparams[lo:lo + len(chosen)] = q.permute(1, 0, 2, 3)
            setattr(self, f"{m}_weight", weight)
            setattr(self, f"{m}_qparams", qparams)
        self.owner = order + [-1] * (self.slots - len(order))
        self.where = {e: s for s, e in enumerate(order)}
        self._views = {m: [self._view(m, s) for s in range(self.slots)] for m in MATRICES}

    def _view(self, m: str, slot: int) -> Any:
        from graft_core.components.quant.formats.int4 import Int4Weight

        b = self.host[m]
        return Int4Weight(b.spec, (b.n, b.k), {"weight": getattr(self, f"{m}_weight")[slot], "qparams": getattr(self, f"{m}_qparams")[slot]})

    def _fetch(self, experts: Any, device: torch.device) -> dict[int, Any]:
        """Start copying the blocks of `experts` to the card on a side stream: an event and the copies, by expert."""
        if self._stream is None:
            self._stream = torch.cuda.Stream(device)
        out = {}
        with torch.cuda.stream(self._stream):
            for e in experts:
                raw = {m: self.host[m].host(e).to(device, non_blocking=True) for m in MATRICES}
                done = torch.cuda.Event()
                done.record(self._stream)
                out[e] = (done, raw)
        return out

    def _place(self, expert: int, fetched: Any, keep: set[int]) -> int:
        """Put a fetched expert into the slot of the least used one that this call does not need any more."""
        done, raw = fetched
        torch.cuda.current_stream().wait_event(done)
        slot = min((s for s, e in enumerate(self.owner) if e not in keep), key=lambda s: (self.owner[s] >= 0, self.uses[self.owner[s]]))
        if self.owner[slot] >= 0:
            del self.where[self.owner[slot]]
        for m in MATRICES:
            w = self.host[m].kernel(raw[m], raw[m].device)
            getattr(self, f"{m}_weight")[slot].copy_(w.weight)
            getattr(self, f"{m}_qparams")[slot].copy_(w.qparams)
        for t in raw.values():
            t.record_stream(torch.cuda.current_stream())
        self.owner[slot], self.where[expert] = expert, slot
        self.misses += 1
        return slot

    # -- the arithmetic --

    def _expert(self, x: torch.Tensor, expert: int, slot: int | None) -> torch.Tensor:
        if slot is not None:
            v = self._views
            return v["down"][slot].matmul(self.act(v["gate"][slot].matmul(x)) * v["up"][slot].matmul(x))
        if self.blocks:
            gate, up, down = (self.host[m].dense(expert, self.compute_dtype).to(x.device) for m in MATRICES)
        else:
            gate, up, down = self.gate[expert], self.up[expert], self.down[expert]
        return F.linear(self.act(F.linear(x, gate)) * F.linear(x, up), down)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        x = hidden_states.to(self.compute_dtype)
        cached = self.blocks and x.device.type == "cuda"
        if cached and not self.owner:
            self._make(x.device)
        if x.shape[0] == 1:  # one token: its experts in the order chosen
            chosen = [int(e) for e in top_k_index[0].tolist()]
            groups = [(e, None, top_k_weights[0, j:j + 1, None]) for j, e in enumerate(chosen)]
        else:
            hit = torch.unique(top_k_index)
            groups = []
            for e in hit.tolist():
                rows, place = torch.where(top_k_index == e)
                groups.append((int(e), rows, top_k_weights[rows, place, None]))
        for e, rows, _ in groups:
            self.uses[e] += 1 if rows is None else int(rows.numel())
        order = list(range(len(groups)))
        fetched: dict[int, Any] = {}
        keep: set[int] = set()
        if cached:
            keep = {e for e, _, _ in groups}
            fetched = self._fetch([e for e in keep if e not in self.where], x.device)
            order.sort(key=lambda n: groups[n][0] in fetched)  # those on the card first, while the others are copied
        done: dict[int, torch.Tensor] = {}
        for n in order:
            e, rows, weight = groups[n]
            slot = None
            if cached:
                slot = self.where[e] if e in self.where else self._place(e, fetched[e], keep)
                keep.discard(e)
            done[n] = self._expert(x if rows is None else x[rows], e, slot) * weight.to(x.dtype)
        out = torch.zeros_like(x)
        for n in sorted(range(len(groups)), key=lambda n: groups[n][0]):  # summed in the order of the experts, as transformers sums them
            rows = groups[n][1]
            out.index_add_(0, torch.zeros(1, dtype=torch.long, device=x.device) if rows is None else rows, done[n])
        return out.to(hidden_states.dtype)
