"""Model adapters: one network call on a batch of conditioning entries, returning the raw prediction.

The model entry's module is the denoising network itself: a diffusers `UNet2DConditionModel` for the SD
family (kind `discrete`) or a `FluxTransformer2DModel` for FLUX.1 (kind `flow`). Every adapter takes
`x_in` already scaled by the model's c_in and repeated once per entry (`[n * B, C, h, w]`), the model
time and the `n` entries, and returns the prediction in float32, `[n * B, C, h, w]`. `extra` holds the merged keyword
arguments of the sampler extensions for this call (`extensions.merge`); None or {} is the plain call. The FLUX
transformer's own forward is used as it is (its double blocks keep the third attention output that the FLUX IP-Adapter
returns through its processors).

An adapter names in `reads` what its network reads beside the prompt, the time and the latent: keyword arguments of extensions and guiders, and
extras that nodes put on the prompts. What a node gives and `reads` does not name is in a warning (`settings.Ledger`). A network that takes
keyword arguments and no others names them with `keywords`; `taken` leaves the rest out of the call.

Optional adapter attributes the denoiser reads (`guidance.py`): `batch_tokens` ("repeat" or "pad": entries of different
sequence lengths share a call; `context_of` builds the batched sequence and its mask) and `per_token_time` (the adapter takes
the model time per token, `t [n * B, N]`, for the inpaint path).
"""

from __future__ import annotations

import inspect
import math
from typing import Any

import torch

from graft_core.flux.blocks import route_through_call_sites
from graft_core.flux.kontext import REFERENCE_KEY, with_reference
from graft_core.flux.sampling import unpack
from graft_core.sampling.extensions import FLUX_LISTS

DEFAULT_GUIDANCE = 3.5
_DTYPES = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16,
           "fp32": torch.float32, "float32": torch.float32}


def expand_batch(t: torch.Tensor, b: int) -> torch.Tensor:
    """`t` as a batch of `b`: a batch of one is repeated (a view), any other is left as it is."""
    return t.expand(b, *t.shape[1:]) if t.shape[0] == 1 else t


def keywords(module: torch.nn.Module, *own: str) -> frozenset[str] | None:
    """The keyword arguments of `module`'s forward that an extension can give: all but `own`, which the adapter fills itself. None when the
    forward does not say (an extension put a wrapper around it)."""
    params = inspect.signature(module.forward).parameters.values()
    return None if any(p.kind is p.VAR_KEYWORD for p in params) else frozenset(p.name for p in params) - {*own}


def taken(extra: dict[str, Any] | None, names: frozenset[str] | None) -> dict[str, Any]:
    """The arguments of `extra` that the network takes."""
    return {k: v for k, v in (extra or {}).items() if names is None or k in names}


def context_of(entries: list[Any], b: int, mode: str | None = None, attr: str = "cross_attn") -> tuple[torch.Tensor, torch.Tensor | None]:
    """The batched token sequence `[n * b, L, D]` of a call's entries and its attention mask `[n * b, L]` (None when no
    entry is masked and nothing was padded). Equal lengths concatenate as they are; "repeat" tiles each entry's tokens to
    the least common multiple of the lengths (unmasked cross-attention is unchanged by repeated keys); "pad" appends zero
    tokens up to the longest, masked out. An entry's own mask is its `attention_mask` extra (`[1 or B, L]`, 1 = token)."""
    seqs = [getattr(e, attr) for e in entries]
    lengths = [int(s.shape[1]) for s in seqs]
    masks = [(e.extras or {}).get("attention_mask") for e in entries]
    if len(set(lengths)) == 1 and all(m is None for m in masks):
        return torch.cat([expand_batch(s, b) for s in seqs]), None
    if mode == "repeat" and all(m is None for m in masks):
        n = math.lcm(*lengths)
        return torch.cat([expand_batch(s.repeat(1, n // s.shape[1], 1), b) for s in seqs]), None
    top = max(lengths)
    out, mask = [], []
    for s, m in zip(seqs, masks):
        s = expand_batch(s, b)
        m = torch.ones(s.shape[:2], device=s.device) if m is None else expand_batch(torch.as_tensor(m, device=s.device).float().reshape(-1, s.shape[1]), b)
        pad = top - s.shape[1]
        out.append(torch.cat([s, s.new_zeros(s.shape[0], pad, s.shape[2])], dim=1) if pad else s)
        mask.append(torch.cat([m, m.new_zeros(m.shape[0], pad)], dim=1) if pad else m)
    return torch.cat(out), torch.cat(mask)


def size_ids(height: int, width: int, crop_top: int = 0, crop_left: int = 0, target: tuple[int, int] | None = None) -> torch.Tensor:
    """SDXL micro-conditioning: [orig_h, orig_w, crop_top, crop_left, target_h, target_w]."""
    th, tw = target or (height, width)
    return torch.tensor([[height, width, crop_top, crop_left, th, tw]], dtype=torch.float32)


def compute_dtype(kind: str, module: torch.nn.Module, descriptor: dict[str, Any]) -> torch.dtype:
    """The dtype the network computes in: the UNet's parameter dtype (fp16 for fp8 storage); FLUX the descriptor's
    `compute_dtype` (bf16 by default, whatever the storage: fp8, GGUF)."""
    if kind == "flow":
        return _DTYPES.get(str(descriptor.get("compute_dtype", "bf16")), torch.bfloat16)
    dtype = next(module.parameters()).dtype
    return dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16


class UnetAdapter:
    """SDXL UNet: cross attention [B, T, 2048], pooled [B, 1280], `time_ids` from the entry (default: the
    latent's own size, no crop)."""

    batch_tokens = "repeat"
    regional_attention = "cross"  # regional prompts couple at the cross-attention calls (sampling/ext/regional)

    def __init__(self, unet: torch.nn.Module, device: torch.device):
        self.unet, self.device = unet, device
        self.dtype = compute_dtype("discrete", unet, {})
        self.reads = keywords(unet, "sample", "timestep", "encoder_hidden_states", "added_cond_kwargs", "return_dict")

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        b = x_in.shape[0] // len(entries)
        h, w = x_in.shape[-2] * 8, x_in.shape[-1] * 8
        dev, dt = self.device, self.dtype
        context = context_of(entries, b, self.batch_tokens)[0].to(dev, dt)
        pooled = torch.cat([expand_batch(e.pooled, b) for e in entries]).to(dev, dt)
        ids = torch.cat([expand_batch(torch.as_tensor(e.extras.get("time_ids", size_ids(h, w))).to(dev, dt).reshape(-1, 6), b)
                         for e in entries])
        timestep = t.to(dev).float().expand(x_in.shape[0])
        out = self.unet(x_in.to(dt), timestep, encoder_hidden_states=context,
                        added_cond_kwargs={"text_embeds": pooled, "time_ids": ids}, **taken(extra, self.reads))
        return out.sample.float()


class FluxAdapter:
    """FLUX.1 transformer: T5 sequence [B, L, 4096], CLIP-L pooled [B, 768], the distilled guidance from the
    entry (dev only; schnell has no guidance embedder), latents packed 2x2 with image ids."""

    regional_attention = "text_first"  # joint attention over [text, image (2x2 packed), references]

    def __init__(self, transformer: torch.nn.Module, device: torch.device, *, guidance: bool, dtype: torch.dtype = torch.bfloat16):
        self.transformer, self.device, self.guidance, self.dtype = transformer, device, guidance, dtype
        if hasattr(transformer, "single_transformer_blocks"):
            route_through_call_sites(transformer)  # attention() and run_blocks call sites (SM17)
        self.keywords = keywords(transformer, "hidden_states", "encoder_hidden_states", "pooled_projections", "timestep", "img_ids", "txt_ids",
                                 "guidance", "return_dict")
        self.reads = None if self.keywords is None else self.keywords | {REFERENCE_KEY, *(("guidance",) if guidance else ())}

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        kw = taken(extra, self.keywords)
        if any(k in kw for k in FLUX_LISTS):
            kw["controlnet_blocks_repeat"] = False  # each extension already expanded its residuals to every block
        nb, _, h, w = x_in.shape
        b = nb // len(entries)
        dev, dt = self.device, self.dtype
        t5 = torch.cat([expand_batch(e.cross_attn, b) for e in entries]).to(dev, dt)
        pooled = torch.cat([expand_batch(e.pooled, b) for e in entries]).to(dev, dt)
        guidance = None
        if self.guidance:
            guidance = torch.cat([torch.full((b,), float(e.extras.get("guidance", DEFAULT_GUIDANCE)), device=dev) for e in entries])
        refs = next((e.extras[REFERENCE_KEY] for e in entries if REFERENCE_KEY in e.extras), None)  # Kontext: reference tokens after the target's, read back only the target's
        tokens, ids, count = with_reference(x_in, refs)
        v = self.transformer(
            hidden_states=tokens.to(dt),
            encoder_hidden_states=t5,
            pooled_projections=pooled,
            timestep=t.reshape(1).expand(nb).to(dev, dt),
            img_ids=ids.to(dev),
            txt_ids=torch.zeros(t5.shape[1], 3, device=dev),
            guidance=guidance,
            return_dict=False,
            **kw,
        )[0]
        return unpack(v[:, :count].float(), h, w)


def adapter_for(kind: str, module: torch.nn.Module, device: torch.device, descriptor: dict[str, Any], *, guidance: bool):
    """The network adapter of the descriptor's family (`FamilySpec.adapter`); an arch no family registered gets
    the adapter of its sampling kind (UNet for discrete, FLUX for flow)."""
    from graft_core.family.registry import find_family

    family = find_family(str(descriptor.get("arch") or ""))
    if family is not None:
        return family.adapter(module, device, descriptor)
    if kind == "discrete":
        return UnetAdapter(module, device)
    return FluxAdapter(module, device, guidance=guidance, dtype=compute_dtype(kind, module, descriptor))
