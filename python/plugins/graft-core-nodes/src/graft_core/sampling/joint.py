"""A joint audio-video latent (`LatentValue.parts`, layout kind "av") as one sampler run: the counterpart of `run.Single`, with the same
methods, so `run.sample` runs both with the same code and every setting reaches both.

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
- Previews show the main video part (its first latent frame).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import graft as g
import torch

from graft_core.family.latent import token_count
from graft_core.latent.masks import mask_for
from graft_core.sampling.guidance import Guided
from graft_core.sampling.model_sampling import SamplingSpec
from graft_core.sampling.state import ANY_SCHEDULE, PartAdapter, PartNoise, PartSampling, PartSigmas, PartState, part_seed

_RANKS = {"image": 4, "video": 5, "audio": 3}
ONE_SCHEDULE = ("uni_pc", "res_multistep", "er_sde")  # samplers that read one sigma for the whole latent


class PartInpaint:
    """Kept parts (given clean, returned unchanged) and per-part noise masks (`run.Inpaint`'s blend per part)."""

    def __init__(self, inner: Guided, pms: PartSampling, masks: dict[str, torch.Tensor], original: PartState, noise: PartState):
        self.inner, self.pms, self.original, self.noise = inner, pms, original, noise
        self.kept = pms.kept
        self.masks = {k: m for k, m in masks.items() if k not in self.kept}

    def _given(self, x: PartState, sigma: PartState) -> PartState:
        out = {}
        for k, v in x.items():
            if k in self.kept:
                out[k] = self.original[k]
            elif k in self.masks:
                m = self.masks[k]
                out[k] = v * m + self.pms.parts[k].noised(self.original[k], self.noise[k], sigma[k]) * (1.0 - m)
            else:
                out[k] = v
        return PartState(out)

    def blend(self, x: PartState, sigma: PartState) -> PartState:
        return self._given(x, sigma)

    def __call__(self, x: PartState, sigma: PartState) -> PartState:
        x0 = self.inner(self._given(x, sigma), sigma)
        out = {}
        for k, v in x0.items():
            if k in self.kept:
                out[k] = self.original[k]
            elif k in self.masks:
                m = self.masks[k]
                out[k] = v * m + self.original[k] * (1.0 - m)
            else:
                out[k] = v
        return PartState(out)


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


def _preview(x0: PartState, main: str) -> torch.Tensor | None:
    """What the preview shows: the main part's first latent frame, still a video latent [B, C, 1, h, w] so the worker can use
    the family's tiny video decoder (a later frame decoded without the ones before it comes out too bright), or the main
    part itself (image)."""
    for k in (main, *x0.keys()):
        v = x0[k]
        if v.ndim == 5:
            return v[:, :, :1]
        if v.ndim == 4:
            return v
    return None


class Joint:
    """One run over a latent with parts (module docstring); the methods are those of `run.Single`."""

    def __init__(self, family: Any, model: g.ModelHandle, latent: g.LatentValue, req: Any):
        from graft_core.sampling.run import sliced_sigmas

        layout = family.layout(model.arch)
        if layout.kind != "av" or not layout.parts:
            raise g.UserError(f"a {model.arch} model samples {layout.kind} latents; this latent has parts {list(latent.parts)}")
        names = list(latent.parts)
        if set(names) != set(layout.parts):
            raise g.UserError(f"a {model.arch} latent has the parts {list(layout.parts)}, this one has {names}")
        self.latent, self.req, self.names, self.main = latent, req, names, names[0]
        self.shapes: dict[str, tuple[int, ...]] = {}
        for k in names:
            t, part = latent.parts[k], layout.parts[k]
            rank = _RANKS.get(part.kind)
            if rank is not None and t.ndim != rank:
                raise g.UserError(f"the {k} part of a {model.arch} latent has rank {rank}, this one is {tuple(t.shape)}")
            if t.shape[1] != part.channels:
                raise g.UserError(f"the {k} part of a {model.arch} latent has {part.channels} channels, this one has {t.shape[1]}")
            self.shapes[k] = tuple(int(n) for n in t.shape)
        self.masks_in = dict(latent.part_masks or {})
        if latent.noise_mask is not None and self.main not in self.masks_in:
            self.masks_in[self.main] = latent.noise_mask
        block = model.descriptor.get("sampling") or {}
        shared, main_denoise = bool(block.get("shared_schedule")), float((block.get("per_part") or {}).get(self.main, {}).get("denoise", 1.0))
        specs, self.mss, self.sigmas, self.full = {}, {}, {}, {}
        kept: set[str] = set()
        for k in names:
            spec, own = _part_spec(model, family, k, k == self.main)
            shape, part = self.shapes[k], layout.parts[k]
            h, w = (shape[-2], shape[-1]) if len(shape) >= 4 else (0, 0)
            ms = spec.build(width=w * part.spatial, height=h * part.spatial, seq=None if len(shape) == 4 else token_count(part, shape),
                            steps=req.steps)
            denoise, mask = float(req.denoise) * float(own.get("denoise", 1.0)), self.masks_in.get(k)
            if denoise <= 0.0 or (mask is not None and float(torch.as_tensor(mask).float().max()) <= 0.0):
                kept.add(k)
                denoise = float(req.denoise) or 1.0  # its schedule only keeps the sampler's arithmetic finite
            wired = req.sigmas if k == self.main else None
            part_req = replace(req, denoise=min(1.0, denoise), sigmas=wired)
            if wired is None and req.sigmas is not None:  # the other parts: the scheduler's schedule of the wired list's length
                part_req.steps = max(1, len(req.sigmas) - 1)
            specs[k], self.mss[k], self.sigmas[k] = spec, ms, sliced_sigmas(ms, part_req)
            if shared and k != self.main and k not in kept and float(own.get("denoise", 1.0)) == main_denoise:
                # one schedule for every part (LTX-2 schedules the audio with the video's shift): the main part's schedule
                self.mss[k], self.sigmas[k], self.full[k] = self.mss[self.main], self.sigmas[self.main].clone(), self.full[self.main]
                continue
            self.full[k] = part_req.add_noise and part_req.start_step <= 0 and (
                part_req.denoise >= 1.0 if wired is None else float(self.sigmas[k][0]) >= float(ms.sigma_max) * (1.0 - 1e-6))
        self.spec, self.main_ms, self.shape, self.kept = specs[self.main], self.mss[self.main], self.shapes[self.main], kept
        self.ms = PartSampling(self.mss, kept)

    @property
    def done(self) -> bool:
        return len(self.kept) == len(self.names) or len(self.main_sigmas) < 2

    @property
    def main_sigmas(self) -> torch.Tensor:
        return self.sigmas[self.main]

    @main_sigmas.setter
    def main_sigmas(self, value: torch.Tensor) -> None:
        self.sigmas[self.main] = value

    def check(self, rows: list[Any]) -> None:
        if any((e.extras or {}).get(k) is not None for e in rows for k in ("mask", "area")):
            raise g.UserError("masked or area conditioning is not supported on joint audio-video latents")
        main = self.main_sigmas.cpu()
        if self.req.sampler in ONE_SCHEDULE and any(not torch.equal(main, v.cpu()) for v in self.sigmas.values()):
            raise g.UserError(f"{self.req.sampler} needs one sigma schedule for every part; the parts' schedules differ ({ANY_SCHEDULE})")

    def start(self, draw: Any, device: Any) -> PartState:
        """The state the sampler starts from; `draw(seed, shape)` is the starting noise of one part."""
        self.schedule = PartSigmas({k: v.to(device) for k, v in self.sigmas.items()})
        self.noise = PartState({k: draw(part_seed(self.req.seed, i), self.shapes[k], lambda seed, i=i: part_seed(seed, i)).to(device, torch.float32)
                                for i, k in enumerate(self.names)})
        self.original = PartState({k: self.latent.parts[k].to(device, torch.float32) for k in self.names})
        first = self.schedule[0]
        self.masks = {k: mask_for(m, self.shapes[k], device).clamp(0, 1) for k, m in self.masks_in.items() if k not in self.kept}
        return PartState({k: self.mss[k].start(self.original[k], self.noise[k], first[k], full=self.full[k])
                          if self.req.add_noise and k not in self.kept else self.original[k] for k in self.names})

    def describe(self) -> str:
        from graft_core.sampling.run import noise_hash

        def way(k: str) -> str:
            s = self.schedule.parts[k]
            return f"{k} kept" if k in self.kept else f"{k} sigma {float(s[0]):.4g} -> {float(s[-1]):.4g}"

        return "; ".join(f"{way(k)}, noise {noise_hash(self.noise[k])}" for k in self.names)

    def network(self, adapter: Any) -> PartAdapter:
        return PartAdapter(adapter)

    def denoiser(self, guided: Guided) -> Any:
        return PartInpaint(guided, self.ms, self.masks, self.original, self.noise) if self.masks or self.kept else guided

    def step_noise(self, x: PartState) -> PartNoise:
        return PartNoise(self.req.seed, x, self.schedule)

    def shown(self, x0: PartState) -> torch.Tensor | None:
        return _preview(x0, self.main)

    def result(self, out: PartState) -> g.LatentValue:
        parts = {k: out[k].float().cpu() for k in self.names}
        return replace(self.latent, samples=parts[self.main], parts=parts)
