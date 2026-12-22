"""What a joint audio-video latent (`LatentValue.parts`, layout kind "av") adds to a sampler run: how each of its parts samples. The run itself is
`run.Run`, the same for every latent, so every setting reaches every part.

- One `ModelSampling` per part, from the descriptor's `sampling.per_part.<name>` block, then (for the main part) the descriptor's own
  `sampling` block, then the family's `SamplingDefaults.per_part[<name>]`, then the family's defaults. Every part has its own sigma
  schedule (H3: video shift 12, audio shift 3) of the same length: the step index is shared. A wired `sigmas` list, and the extensions'
  `sigmas`, replace the main part's schedule only. With `shared_schedule` in the descriptor's `sampling` block every part at the main
  part's denoise takes the main part's schedule (LTX-2).
- One network call per step: the adapter gets `x_in` and `t` as PartStates (index them by part name) and returns a dict (or PartState) of
  per-part predictions.
- Per-part denoise: the descriptor's `sampling.per_part.<name>.denoise` (node AVPartSampling) times the Sampler's denoise. A part at
  denoise 0, or whose noise mask is all 0, is kept: the network sees it clean at model time 0 and it comes back unchanged. Per-part noise
  masks are `LatentValue.part_masks` (the main part may use `noise_mask`); a partial mask blends as the single-part inpaint path does.
- Noise: the main part draws `ctx.noise(seed)` exactly as a single-part run would; part k > 0 uses the seed `part_seed(seed, k)`, so parts
  never share noise. Ancestral and SDE noise and the extensions' `noise` follow the same rule. Each part's noise hash is logged.
- Every part but the main one knows the main part's model sampling (`ms.lead`, with its token count `seq`), so a scheduler can place it on
  the main part's clock (`sana_video25_fewstep`).
- Previews show the main video part (its first latent frame).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import graft as g
import torch

from graft_core.sampling.model_sampling import SamplingSpec
from graft_core.sampling.run import RANKS, Part, Request, size_of
from graft_core.sampling.state import ANY_SCHEDULE, PartState

ONE_SCHEDULE = ("uni_pc", "res_multistep", "er_sde")  # samplers that read one sigma for the whole latent


def _part_spec(model: g.ModelHandle, family: Any, name: str, main: bool) -> tuple[SamplingSpec, dict]:
    """The part's SamplingSpec and its descriptor block (module docstring: the precedence)."""
    descriptor = model.descriptor
    top = dict(descriptor.get("sampling") or {})
    own = dict((top.get("per_part") or {}).get(name) or {})
    defaults = family.sampling(model.arch)
    d = (defaults.per_part or {}).get(name) or defaults
    block = {"kind": d.kind, "prediction": d.prediction, "ztsnr": d.ztsnr, "shift": dict(d.shift), "guidance": d.guidance_embed}
    if main:
        block.update({k: v for k, v in top.items() if k != "per_part"})
    block.update(own)
    return SamplingSpec.of({"sampling": block}, model.arch), own


def preview(x0: PartState) -> torch.Tensor | None:
    """What the preview shows: the main part's first latent frame, still a video latent [B, C, 1, h, w] so the worker can use
    the family's tiny video decoder (a later frame decoded without the ones before it comes out too bright), or the main
    part itself (image)."""
    for v in x0.values():
        if v.ndim == 5:
            return v[:, :, :1]
        if v.ndim == 4:
            return v
    return None


def parts_of(family: Any, model: g.ModelHandle, latent: g.LatentValue, req: Request) -> dict[str, Part]:
    """The parts of a joint latent, the main one (the picture) first."""
    layout = family.layout(model.arch)
    if layout.kind != "av" or not layout.parts:
        raise g.UserError(f"a {model.arch} model samples {layout.kind} latents; this latent has parts {list(latent.parts)}")
    names = list(latent.parts)
    if set(names) != set(layout.parts):
        raise g.UserError(f"a {model.arch} latent has the parts {list(layout.parts)}, this one has {names}")
    for k in names:
        t, part = latent.parts[k], layout.parts[k]
        rank = RANKS.get(part.kind)
        if rank is not None and t.ndim != rank:
            raise g.UserError(f"the {k} part of a {model.arch} latent has rank {rank}, this one is {tuple(t.shape)}")
        if t.shape[1] != part.channels:
            raise g.UserError(f"the {k} part of a {model.arch} latent has {part.channels} channels, this one has {t.shape[1]}")
    main, masks = names[0], dict(latent.part_masks or {})
    if latent.noise_mask is not None:
        masks.setdefault(main, latent.noise_mask)
    shared = bool((model.descriptor.get("sampling") or {}).get("shared_schedule"))
    out: dict[str, Part] = {}
    own_denoise: dict[str, float] = {}
    for k in names:
        spec, own = _part_spec(model, family, k, k == main)
        ms = spec.build(**size_of(layout.parts[k], tuple(latent.parts[k].shape)), steps=req.steps)
        if k != main:
            ms.lead = out[main].ms
        own_denoise[k] = float(own.get("denoise", 1.0))
        denoise, mask = float(req.denoise) * own_denoise[k], masks.get(k)
        kept = denoise <= 0.0 or (mask is not None and float(torch.as_tensor(mask).float().max()) <= 0.0)
        if kept:
            denoise = float(req.denoise) or 1.0  # its schedule only keeps the sampler's arithmetic finite
        part_req = replace(req, denoise=min(1.0, denoise), sigmas=req.sigmas if k == main else None)
        if k != main and req.sigmas is not None:  # the other parts: the scheduler's schedule of the wired list's length
            part_req.steps = max(1, len(req.sigmas) - 1)
        if shared and k != main and not kept and own_denoise[k] == own_denoise[main]:
            # one schedule for every part (LTX-2 schedules the audio with the video's shift): the main part's
            ms, part_req = out[main].ms, out[main].req
        out[k] = Part(latent.parts[k], spec, ms, part_req, mask, kept)
    return out


def check(parts: dict[str, Part], rows: list[Any]) -> None:
    """What a joint latent cannot take."""
    if any((e.extras or {}).get(k) is not None for e in rows for k in ("mask", "area")):
        raise g.UserError("masked or area conditioning is not supported on joint audio-video latents")
    main, sampler = next(iter(parts.values())), next(iter(parts.values())).req.sampler
    if sampler in ONE_SCHEDULE and any(not torch.equal(main.sigmas.cpu(), p.sigmas.cpu()) for p in parts.values()):
        raise g.UserError(f"{sampler} needs one sigma schedule for every part; the parts' schedules differ ({ANY_SCHEDULE})")
