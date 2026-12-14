"""Decoupled cross attention on the SDXL UNet (contract control-media.md section 8).

Every cross-attention layer (`attn2`) gets a processor that wraps the layer's own processor: the text attention
runs unchanged (bit for bit), then for every active adapter of the current network call

    out += to_out(w_layer * attn(q, k_ip, v_ip) * mask)        (to_out without its bias; / rescale_output_factor)

where `q` is the layer's query of the hidden states, `k_ip` / `v_ip` the adapter's per-layer projections of the
image tokens, `w_layer` the adapter weight for this layer's block (`weights`) and `mask` the adapter's attention
mask resized to the layer's token grid (cut to the sampler's region first). Adding through `to_out` is the
reference formula (`to_out(attn_text + w * attn_image)`) because `to_out` is linear. InstantID's image tokens (from a
face embedding) take this same path.

PuLID adapters (`method` ortho_v2 or ortho) add their identity attention orthogonally to the text attention, before
`to_out` (the PuLID formula; its tokens carry the release's zero padding): with `h` the text attention and `i` the
identity attention of the same query (per row, sums over the sequence),

    p = (sum(h * i) / sum(h * h)) * h
    ortho_v2: h += w * (i + (a - 1) * p),  a = the share of the query's softmax over the first 5 identity tokens
    ortho:    h += w * (i - p)

On a layer where such an adapter is live the processor computes the text attention itself (the same projections and
`attention()` call as the layer's processor), adds the plain adapters and the identity terms, then applies `to_out`.
Every attention here goes through `graft_core.components.attention.attention` (seam SM17).

Layers are matched in the reference releases' order: the UNet's attention processors in registration order, and
the file's layer numbers in ascending order (one per cross-attention layer). `IpRun` holds the per-run state:
`plan()` is called before each network call with its rows and sigma and decides which adapter applies to which
batch rows with which per-layer weights; the processors read the plan. `install` swaps the processors in and
returns the originals; `restore` puts them back.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import graft as g
import torch

from graft_control import hint as hints
from graft_control.control_base import ident
from graft_control.ipadapter.records import ORTHO_V2, IpAdapter, adapters_of
from graft_control.ipadapter.weights import Block, blocks_of, layer_weights
from graft_control.window import Window
from graft_core.components.attention import attention
from graft_core.sampling.model_sampling import ModelSampling

CROSS = "attn2.processor"
ID_TOKENS = 5  # PuLID's ortho_v2 weighs the projection by the query's attention share on the first identity tokens


def cross_attention_names(network: torch.nn.Module) -> list[str]:
    return [n for n in network.attn_processors if n.endswith(CROSS)]


@dataclass
class Part:
    """One adapter slot of a network call: the batch rows it covers and its tokens, weights and masks there."""

    layers: Any  # IpLayers
    rows: torch.Tensor  # long, batch row indices of the call
    tokens: torch.Tensor  # [R, T, cross_dim] on the device, in the layers' dtype
    scales: torch.Tensor  # [n_layers, R] float32
    live: list[bool]  # per layer: any row with a non-zero weight
    masks: list[torch.Tensor | None]  # per member (b rows each), frame space [1, H, W]
    b: int
    grids: dict[int, torch.Tensor | None] = field(default_factory=dict)  # sequence length -> [R, L, 1]
    method: str = ""  # "" plain decoupled attention; ORTHO / ORTHO_V2 the PuLID identity terms


class IpRun:
    """Per-run IP-Adapter state (module docstring); `modules` maps layers descriptor keys to live `IpLayers`."""

    def __init__(self, modules: Mapping[str, Any], ms: ModelSampling, device: torch.device, names: list[str],
                 region: hints.RegionLike | None = None, blocks: list[Block] | None = None, families: set[str] | None = None):
        self.modules, self.ms, self.device, self.region = dict(modules), ms, torch.device(device), region
        self.families = families  # None: every adapter of the entries; else only these families (another run takes the rest)
        self.names = names
        self.blocks: list[Block] = blocks if blocks is not None else blocks_of(names)
        self.parts: list[Part] = []
        self.latent = (0, 0)
        self.sigma, self.entries, self.b = 0.0, [], 1  # of the current call (the FLUX regional composite reads them)
        self._parsed: dict[int, tuple[g.CondEntry, list[IpAdapter]]] = {}
        self._windows: dict[tuple[float, float], Window] = {}
        self._weights: dict[tuple[str, float, float], torch.Tensor] = {}
        self._tokens: dict[tuple, torch.Tensor] = {}
        self._masks: dict[tuple, torch.Tensor] = {}
        self.calls = self.active_calls = self.applied = 0

    # -- planning, once per network call --

    def _adapters(self, entry: g.CondEntry) -> list[IpAdapter]:
        hit = self._parsed.get(id(entry))
        if hit is None or hit[0] is not entry:
            found = adapters_of(entry)
            if self.families is not None:
                found = [a for a in found if a.family in self.families]
            hit = self._parsed[id(entry)] = (entry, found)
        return hit[1]

    def _layer_weights(self, a: IpAdapter) -> torch.Tensor:
        key = (a.weight_type, a.weight, a.weight_composition)
        if key not in self._weights:
            self._weights[key] = torch.tensor(layer_weights(*key, self.blocks), dtype=torch.float32, device=self.device)
        return self._weights[key]

    def _active(self, a: IpAdapter, sigma: torch.Tensor) -> bool:
        key = (a.start_percent, a.end_percent)
        if key not in self._windows:
            self._windows[key] = Window.of(self.ms, *key)
        return self._windows[key].active(sigma)

    def _device_tokens(self, a: IpAdapter, dtype: torch.dtype) -> torch.Tensor:
        key = (ident(a.tokens), dtype)
        if key not in self._tokens:
            self._tokens[key] = a.tokens.to(self.device, dtype)
        return self._tokens[key]

    def plan(self, x_in: torch.Tensor, sigma: torch.Tensor, rows: list[g.CondEntry]) -> None:
        """Which adapter applies to which rows of this call (`x_in` is `[len(rows) * B, C, h, w]`)."""
        self.calls += 1
        b = x_in.shape[0] // len(rows)
        self.latent = (int(x_in.shape[-2]), int(x_in.shape[-1]))
        self.sigma, self.entries, self.b = float(sigma.flatten()[0]), list(rows), b
        slots: dict[tuple, list[tuple[int, IpAdapter]]] = {}
        for r, entry in enumerate(rows):
            seen: Counter[str] = Counter()
            for a in self._adapters(entry):
                key = a.model["key"]
                j, seen[key] = seen[key], seen[key] + 1
                if key not in self.modules:
                    raise g.ModelLoadError(f"IP-Adapter {a.model.get('name', key[:12])} is not loaded for this run")
                if self._active(a, sigma) and bool(self._layer_weights(a).any()):
                    slots.setdefault((key, j, a.tokens.shape[1], a.method), []).append((r, a))
        parts = []
        for (key, _, _, method), members in slots.items():
            layers = self.modules[key]
            dt = next(layers.parameters()).dtype
            idx = torch.cat([torch.arange(r * b, (r + 1) * b) for r, _ in members]).to(self.device)
            tokens = torch.cat([self._device_tokens(a, dt).expand(b, -1, -1) for _, a in members])
            scales = torch.stack([self._layer_weights(a) for _, a in members], dim=1).repeat_interleave(b, dim=1)
            parts.append(Part(layers, idx, tokens, scales, (scales != 0).any(dim=1).tolist(), [a.mask for _, a in members], b,
                              method=method))
        self.parts = parts
        self.active_calls += bool(parts)

    # -- inside the processors --

    def _grid(self, length: int) -> tuple[int, int]:
        h, w = self.latent
        for f in (1, 2, 4, 8, 16, 32, 64):
            gh, gw = math.ceil(h / f), math.ceil(w / f)
            if gh * gw == length:
                return gh, gw
        raise RuntimeError(f"cannot place a sequence of {length} tokens on a {h}x{w} latent")

    def _mask_grid(self, part: Part, length: int) -> torch.Tensor | None:
        if length in part.grids:
            return part.grids[length]
        if all(m is None for m in part.masks):
            part.grids[length] = None
            return None
        gh, gw = self._grid(length)
        pieces = []
        for m in part.masks:
            if m is None:
                pieces.append(torch.ones(part.b, length, 1, device=self.device))
                continue
            key = (ident(torch.as_tensor(m)), gh, gw, self.latent)
            if key not in self._masks:
                grid = hints.prepare(torch.as_tensor(m), gw, gh, "stretch", self.region)  # [1, 1, gh, gw]
                self._masks[key] = grid.reshape(1, length, 1).to(self.device, torch.float32)
            pieces.append(self._masks[key].expand(part.b, -1, -1))
        part.grids[length] = torch.cat(pieces)
        return part.grids[length]

    def attend(self, index: int, heads: int, query: Callable[[], torch.Tensor]) -> torch.Tensor | None:
        """The weighted, masked image attention of every active adapter on layer `index`, summed (`[N, L, inner]`, zero on
        rows without an adapter), or None; `query()` gives the layer's query of the call (`[N, L, inner]`), computed
        only when some adapter is live there."""
        acc = q = None
        for part in self.parts:
            if not part.live[index] or part.method:
                continue
            if q is None:
                q = query()
            n, length, inner = part.rows.numel(), q.shape[1], q.shape[2]
            k, v = part.layers.layers[index](part.tokens)
            qp = q.index_select(0, part.rows).view(n, length, heads, -1).transpose(1, 2)
            kp, vp = (t.to(q.dtype).view(n, -1, heads, inner // heads).transpose(1, 2) for t in (k, v))
            o = attention(qp, kp, vp).transpose(1, 2).reshape(n, length, inner)
            o = (o * part.scales[index].view(-1, 1, 1)).to(q.dtype)  # weight applied in float32, as the references do
            mask = self._mask_grid(part, length)
            if mask is not None:
                o = o * mask.to(o.dtype)
            if acc is None:
                acc = torch.zeros_like(q)
            acc.index_add_(0, part.rows, o)
            self.applied += 1
        return acc

    def delta(self, index: int, attn: Any, hidden: torch.Tensor) -> torch.Tensor | None:
        """What the active adapters add to UNet layer `index`'s output for `hidden` (`[N, L, C]`), or None."""
        acc = self.attend(index, attn.heads, lambda: attn.to_q(hidden))
        if acc is None:
            return None
        proj = attn.to_out[0]
        out = proj(acc)
        if getattr(proj, "bias", None) is not None:
            out = out - proj.bias.to(out.device, out.dtype)
        return out / attn.rescale_output_factor

    def ortho_live(self, index: int) -> bool:
        return any(p.live[index] and p.method for p in self.parts)

    def cross_with_identity(self, index: int, attn: Any, hidden: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Layer `index`'s whole cross attention with the plain adapters and the PuLID identity terms (module docstring)."""
        q, k, v = attn.to_q(hidden), attn.to_k(context), attn.to_v(context)
        n, length, inner = q.shape
        heads = attn.heads
        head = inner // heads
        qh = q.view(n, -1, heads, head).transpose(1, 2)
        kh, vh = (t.view(n, -1, heads, head).transpose(1, 2) for t in (k, v))
        text = attention(qh, kh, vh).transpose(1, 2).reshape(n, length, inner).to(q.dtype)
        total = text.clone()
        plain = self.attend(index, heads, lambda: q)
        if plain is not None:
            total = total + plain
        for part in self.parts:
            if not part.live[index] or not part.method:
                continue
            rows = part.rows
            r = rows.numel()
            kid, vid = part.layers.layers[index](part.tokens)
            kp, vp = (t.to(q.dtype).view(r, -1, heads, head).transpose(1, 2) for t in (kid, vid))
            qp = qh.index_select(0, rows)
            ident_h = attention(qp, kp, vp).transpose(1, 2).reshape(r, length, inner).float()
            base = text.index_select(0, rows).float()
            proj = (base * ident_h).sum(-2, keepdim=True) / (base * base).sum(-2, keepdim=True) * base
            if part.method == ORTHO_V2:
                share = torch.softmax(qp.float() @ kp.float().transpose(-2, -1), dim=-1).mean(1)[:, :, :ID_TOKENS].sum(-1, keepdim=True)
                add = ident_h + (share - 1.0) * proj
            else:
                add = ident_h - proj
            add = add * part.scales[index].view(-1, 1, 1)
            mask = self._mask_grid(part, length)
            if mask is not None:
                add = add * mask
            total.index_add_(0, rows, add.to(total.dtype))
            self.applied += 1
        out = attn.to_out[1](attn.to_out[0](total))
        if getattr(attn, "residual_connection", False):
            out = out + hidden
        return out / attn.rescale_output_factor


class IpProcessor:
    """The layer's own processor plus the decoupled image attention of the current plan."""

    def __init__(self, original: Any, run: IpRun, index: int):
        self.original, self.run, self.index = original, run, index

    def __call__(self, attn: Any, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor | None = None,
                 attention_mask: torch.Tensor | None = None, temb: torch.Tensor | None = None, *args: Any, **kwargs: Any) -> torch.Tensor:
        run = self.run
        if run.parts and encoder_hidden_states is not None and run.ortho_live(self.index):
            if attention_mask is not None:
                raise g.Unsupported("PuLID on a cross-attention layer with an attention mask is not supported")
            return run.cross_with_identity(self.index, attn, hidden_states, encoder_hidden_states)
        out = self.original(attn, hidden_states, encoder_hidden_states, attention_mask, temb, *args, **kwargs)
        if not self.run.parts:
            return out
        extra = self.run.delta(self.index, attn, hidden_states)
        return out if extra is None else out + extra


def check_fit(network: torch.nn.Module, names: list[str], modules: Mapping[str, Any]) -> None:
    """Every adapter has one layer per cross-attention layer, with the layer's widths."""
    attns = [network.get_submodule(n[: -len(".processor")]) for n in names]
    for key, layers in modules.items():
        if len(layers.layers) != len(attns):
            raise g.ModelLoadError(f"this IP-Adapter has {len(layers.layers)} attention layers but the UNet has {len(attns)} "
                                    "cross-attention layers (another base model family?)")
        for name, layer, attn in zip(layers.numbers, layers.layers, attns):
            if attn.spatial_norm is not None or attn.group_norm is not None:
                raise g.Unsupported("IP-Adapter layers on attention with spatial or group norm are not supported")
            if layer.to_k_ip.out_features != attn.to_q.out_features or layer.to_k_ip.in_features != attn.to_k.in_features:
                raise g.ModelLoadError(f"IP-Adapter layer {name} ({layer.to_k_ip.in_features}->{layer.to_k_ip.out_features}) does not "
                                        f"fit the UNet's cross attention ({attn.to_k.in_features}->{attn.to_q.out_features})")


def install(network: torch.nn.Module, run: IpRun, processor: Callable[[Any, IpRun, int], Any] | None = None) -> dict[str, Any]:
    """Swap a `processor(original, run, index)` (default `IpProcessor`) onto every layer of `run.names`; returns the
    original processors (all layers)."""
    make = processor or IpProcessor
    originals = dict(network.attn_processors)
    position = {n: i for i, n in enumerate(run.names)}
    swapped = {n: make(p, run, position[n]) if n in position else p for n, p in originals.items()}
    try:
        network.set_attn_processor(swapped)
    except Exception:
        network.set_attn_processor(dict(originals))
        raise
    return originals


def restore(network: torch.nn.Module, originals: dict[str, Any]) -> None:
    network.set_attn_processor(dict(originals))  # diffusers pops from the dict it is given
