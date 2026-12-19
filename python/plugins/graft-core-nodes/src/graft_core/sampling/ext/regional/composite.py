"""Regional conditioning (X2): masks and areas on conditioning entries, composited in the sampler.

Entries carry the SDK's `CondEntry.mask` (pixel space), `area` (`[x, y, w, h]` in latent cells, or fractions of the frame
with `area_unit = "fraction"`), `mask_strength` and `set_cond_area`, stored in the entry's extras (`graft.values.REGIONAL`,
`REGIONAL_MASK`). Any entry with them makes the sampler build `Regional` (`register_extension` on the `regional` key);
without one nothing here runs. No family code: every family's adapter gets ordinary calls.

- Weights (the entry-combine hook, one CFG side at a time; a side without a regional entry is left alone): a regional entry
  weighs its mask resized to the latent (`latent.masks.mask_for`: per latent frame for 5-D) times its area rectangle times
  `mask_strength` times the entry's own weight (`guidance._weight`: `strength`); an unmasked background (scene) entry
  weighs what the regional ones leave, clamp(1 - their sum, 0, 1), but never less than `SCENE_SHARE`, so the scene prompt
  keeps its hold over the whole picture (regions blend into one scene instead of becoming separate pictures). The weights
  are normalised by their sum (`guidance.combine`), so feathered and overlapping masks blend. Where nothing covers a cell, the entries whose prediction covers the whole latent
  share it equally (a warning says so: give a background entry).
- Area entries, and masks with `set_cond_area = "mask_bounds"` (the area is the mask's bounding box), run the network on the
  cropped latent (the `model_call` wrapper; crops aligned to the family's pixel multiple; rows of one crop share a call) and
  are pasted back; outside the crop their weight is 0, and an area's weight ramps up over `FEATHER` cells (at most a
  quarter of the area's side) inside every edge that is not the latent's border, so the area fades into the scene. With per-token model time (inpainting on such adapters) calls are not cropped; a network
  that refuses a crop (a spatial input in the entry's extras) runs uncropped from then on, with the area as a weight only.
  The extensions' kwargs (ControlNet residuals) are computed for the cropped input: a control hint is resized to the crop.
- Attention coupling (adapters that name their token layout in `regional_attention`: "cross" for UNet cross-attention,
  "text_first" / "image_first" for joint text-image attention, image tokens packed `token_patch`): the rows of a side run in
  one call and, at every attention call, the image tokens' outputs of those rows are replaced by their blend under the same
  normalised weights (each region's queries read their own prompt; the scene's share everywhere), so every row carries the
  one shared picture and the regions cannot become separate pictures with a seam (attention couple; Chen et al. 2024,
  "Training-free Regional Prompting for Diffusion Transformers", for the joint-attention form). Regional rows take the
  scene entry's pooled vector, so the rows' modulation is the same too. Areas and mask bounds are not cropped then: the
  area (feathered) is a weight like a mask, so the whole picture stays one call. Rows of a side split over calls (more
  rows than the CFG batch) fall back to the composite alone (a log line says so).
- A zero-strength regional entry weighs nothing anywhere: its row is left out of the network calls (its prediction is
  zeros under a weight of 0), so the calls, and the picture, are those without it.
- CFG is mixed after the composite, so every region gets CFG against the unchanged negative side (with weights summing to 1,
  CFG of the composite is the composite of per-region CFG); guiders, references, FLUX.1 guidance, CFG modes, the expert
  hand-off and the step cache see ordinary calls.
- On a joint audio-video latent the picture parts are composited per cell and the audio hears each entry by its mean share
  of the frame (areas are weights only there).
- In a sampler region (a tile, a detection crop), masks and areas are given in the frame and cut to the region.
- Cost: each regional entry is one more row per step (rows of equal shape share a call as before); each crop is its own call.
"""

from __future__ import annotations

import math
from typing import Any

import graft as g
import torch
from graft.memory import is_out_of_memory
from graft.values import REGIONAL, REGIONAL_MASK

from graft_core.components import attention as call_site
from graft_core.family.registry import find_family
from graft_core.latent.masks import mask_for
from graft_core.sampling import extensions
from graft_core.sampling.guidance import _weight
from graft_core.sampling.settings import tell

FEATHER = 12  # latent cells (96 pixels at 8 per cell)
SCENE_SHARE = 0.3  # the least weight an unmasked (scene) entry keeps beside regional entries
EPS = 1e-6
STYLES = ("cross", "text_first", "image_first")
Crop = tuple[int, int, int, int]  # y0, y1, x0, x1 in latent cells


def is_regional(entry: Any) -> bool:
    return REGIONAL in (entry.extras or {})


def _spec(entry: Any) -> dict[str, Any]:
    return (entry.extras or {}).get(REGIONAL) or {}


def is_silent(entry: Any) -> bool:
    """A regional entry of strength 0: it weighs nothing anywhere, so its network row is not run."""
    return is_regional(entry) and float(_spec(entry).get("mask_strength", 1.0)) == 0.0


def _ramp(n: int, lo: int, hi: int, feather: int, at_start: bool, at_end: bool) -> torch.Tensor:
    """1-D weight over n cells: 1 inside [lo, hi), 0 outside, ramping over `feather` cells at inner edges."""
    w = torch.zeros(n)
    if hi <= lo:
        return w
    idx = torch.arange(lo, hi, dtype=torch.float32)
    v = torch.ones(hi - lo)
    if feather > 0 and not at_start:
        v = torch.minimum(v, (idx - lo + 1) / (feather + 1))
    if feather > 0 and not at_end:
        v = torch.minimum(v, (hi - idx) / (feather + 1))
    w[lo:hi] = v
    return w


class Regional:
    """The sampler extension of one run (module docstring)."""

    def __init__(self, info: Any, rows: list[Any]):
        self.info = info
        family = find_family(info.arch)
        layout = family.layout(info.arch) if family is not None else None
        self.spatial = int(getattr(layout, "spatial", 8) or 8)
        self.multiple = max(1, int(getattr(layout, "pixel_multiple", self.spatial) or self.spatial) // self.spatial)
        self.region = getattr(info, "region", None)
        self.no_crop = False
        self._crops: dict[tuple, Crop | None] = {}
        self._weights: dict[tuple, torch.Tensor] = {}
        self._warned: set[str] = set()
        self.crop_calls = 0
        self.style: str | None = None  # attention coupling layout (`bind_sides`), None: composite only
        self.patch = 2
        self.side_of: dict[int, int] = {}
        self.sides: list[list[Any]] = []
        self.coupled_calls = 0
        self.blended = False  # a side had another prompt beside the regional one
        regional = [r for r in rows if is_regional(r)]
        self._log("regional conditioning: %d regional entr%s of %d (%d with an area or mask bounds)", len(regional),
                  "y" if len(regional) == 1 else "ies", len(rows),
                  sum(1 for r in regional if _spec(r).get("area") is not None or _spec(r).get("set_cond_area") == "mask_bounds"))

    def _log(self, msg: str, *args: Any) -> None:
        log = getattr(getattr(self.info, "ctx", None), "log", None)
        if log is not None:
            log.info(msg, *args)

    def _warn_once(self, key: str, msg: str, *args: Any) -> None:
        if key not in self._warned:
            self._warned.add(key)
            self._log(msg, *args)

    # ---- geometry ------------------------------------------------------------------------------------------------

    def _frame(self, h: int, w: int) -> tuple[float, float, float, float, float, float]:
        """(frame width, frame height, region x, y, width, height) in pixels; no region: the latent's own frame."""
        r = self.region
        if r is None:
            fw, fh = float(w * self.spatial), float(h * self.spatial)
            return fw, fh, 0.0, 0.0, fw, fh
        return float(r.frame_width), float(r.frame_height), float(r.x), float(r.y), float(r.width), float(r.height)

    def mask(self, entry: Any, shape: tuple[int, ...], device: Any) -> torch.Tensor | None:
        """The entry's mask as `[B or 1, 1, *dims]` on the latent (cut to the sampler region first), or None."""
        m = (entry.extras or {}).get(REGIONAL_MASK)
        if m is None:
            return None
        m = torch.as_tensor(m).float()
        if m.ndim == 1:
            raise ValueError("a regional mask needs at least two dimensions (height, width)")
        if self.region is not None:
            fw, fh, rx, ry, rw, rh = self._frame(1, 1)
            mh, mw = m.shape[-2:]
            x0, x1 = int(math.floor(rx * mw / fw)), int(math.ceil((rx + rw) * mw / fw))
            y0, y1 = int(math.floor(ry * mh / fh)), int(math.ceil((ry + rh) * mh / fh))
            m = m[..., max(0, y0) : max(y0 + 1, min(mh, y1)), max(0, x0) : max(x0 + 1, min(mw, x1))]
        return mask_for(m, tuple(shape), device).clamp(0.0, 1.0)

    def area(self, entry: Any, h: int, w: int) -> tuple[int, int, int, int] | None:
        """The entry's area as (y0, y1, x0, x1) cells of this latent (clipped; possibly empty), or None."""
        spec = _spec(entry)
        area = spec.get("area")
        if area is None:
            return None
        x, y, aw, ah = (float(v) for v in area)
        fw, fh, rx, ry, rw, rh = self._frame(h, w)
        if spec.get("area_unit", "latent") == "fraction":
            px, py, pw, ph = x * fw, y * fh, aw * fw, ah * fh
        else:
            s = self.spatial
            px, py, pw, ph = x * s, y * s, aw * s, ah * s
        cx0, cx1 = (px - rx) * w / rw, (px + pw - rx) * w / rw
        cy0, cy1 = (py - ry) * h / rh, (py + ph - ry) * h / rh
        x0, x1 = max(0, min(w, int(math.floor(cx0 + 1e-6)))), max(0, min(w, int(math.ceil(cx1 - 1e-6))))
        y0, y1 = max(0, min(h, int(math.floor(cy0 + 1e-6)))), max(0, min(h, int(math.ceil(cy1 - 1e-6))))
        return y0, max(y0, y1), x0, max(x0, x1)

    def crop(self, entry: Any, shape: tuple[int, ...], device: Any = None) -> Crop | None:
        """The latent crop the entry's network call runs on, or None (the whole latent)."""
        if not is_regional(entry) or self.no_crop or len(shape) < 4:
            return None
        key = (id(entry.extras), tuple(shape[2:]))
        if key in self._crops:
            return self._crops[key]
        h, w = int(shape[-2]), int(shape[-1])
        box = self.area(entry, h, w)
        if _spec(entry).get("set_cond_area") == "mask_bounds":
            m = self.mask(entry, (1, 1, *shape[2:]), device)
            if m is not None:
                nz = (m > EPS).reshape(-1, h, w).any(0)
                rows, cols = nz.any(1).nonzero().flatten(), nz.any(0).nonzero().flatten()
                if len(rows):
                    mb = (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)
                    box = mb if box is None else (max(box[0], mb[0]), min(box[1], mb[1]), max(box[2], mb[2]), min(box[3], mb[3]))
        crop = None
        if box is not None and box[1] > box[0] and box[3] > box[2]:
            k = self.multiple
            y0, y1 = self._align(box[0], box[1], h, k)
            x0, x1 = self._align(box[2], box[3], w, k)
            crop = None if (y0, y1, x0, x1) == (0, h, 0, w) else (y0, y1, x0, x1)
        self._crops[key] = crop
        return crop

    @staticmethod
    def _align(lo: int, hi: int, n: int, k: int) -> tuple[int, int]:
        lo, hi = (lo // k) * k, min(n, -(-hi // k) * k)
        if hi - lo < k:  # at least one multiple
            lo = max(0, min(lo, n - k))
            hi = min(n, lo + k)
        return lo, hi

    def region_weight(self, entry: Any, like: torch.Tensor) -> torch.Tensor:
        """Mask x area rectangle x mask_strength of a regional entry on `like`'s latent, `[B or 1, 1, *dims]`."""
        shape = tuple(like.shape)
        key = (id(entry.extras), shape[2:], str(like.device))
        cached = self._weights.get(key)
        if cached is not None:
            return cached
        dims = shape[2:]
        weight = torch.ones((1, 1, *dims), device=like.device)
        m = self.mask(entry, shape, like.device)
        if m is not None:
            weight = weight * m
        if len(shape) >= 4:
            h, w = int(shape[-2]), int(shape[-1])
            box = self.area(entry, h, w)
            if box is not None:
                y0, y1, x0, x1 = box
                f = min(FEATHER, max(0, (y1 - y0) // 4), max(0, (x1 - x0) // 4))
                ry = _ramp(h, y0, y1, f, y0 == 0, y1 == h)
                rx = _ramp(w, x0, x1, f, x0 == 0, x1 == w)
                weight = weight * (ry[:, None] * rx[None, :]).to(like.device)
            crop = self.crop(entry, shape, like.device)
            if crop is not None:
                y0, y1, x0, x1 = crop
                inside = torch.zeros((h, w), device=like.device)
                inside[y0:y1, x0:x1] = 1.0
                weight = weight * inside
        weight = weight * float(_spec(entry).get("mask_strength", 1.0))
        self._weights[key] = weight
        return weight

    # ---- attention coupling --------------------------------------------------------------------------------------

    def bind_sides(self, model: Any, positive: list[Any], negative: list[Any] | None) -> None:
        """Called by the denoiser once with its network adapter and both sides: turns attention coupling on when the
        adapter names its token layout (module docstring) and the latent is an image (`[B, C, h, w]`)."""
        self.sides = [[e for e in side if not is_silent(e)] for side in (positive or [], negative or [])]
        self.side_of = {id(e.extras): i for i, side in enumerate(self.sides) for e in side}
        style = getattr(model, "regional_attention", None)
        shape = tuple(getattr(self.info, "latent_shape", ()) or ())
        if style not in STYLES or (shape and len(shape) != 4):
            self.style = None
            return
        self.style = style
        self.patch = int((getattr(model, "token_patch", None) or (1, 2, 2))[-1]) if style != "cross" else 1
        self.no_crop = True  # areas weigh like masks: every row of a side sees the whole picture in one call
        self._crops.clear()
        self._weights.clear()
        self._log("regional conditioning: attention coupling (%s): each region's image tokens read their own prompt, "
                  "all rows share one picture", style)

    def _plans(self, x_in: torch.Tensor, rows: list[Any], sigma: Any) -> list[tuple[list[int], list[torch.Tensor]]]:
        """Per side with a regional row in this call: (row indexes, normalised weights `[1 or B, 1, h, w]`)."""
        b = x_in.shape[0] // max(1, len(rows))
        like = x_in[:b]
        groups: dict[int, list[int]] = {}
        for j, r in enumerate(rows):
            s = self.side_of.get(id(r.extras))
            if s is not None:
                groups.setdefault(s, []).append(j)
        plans = []
        for s, js in groups.items():
            if len(js) < 2 or not any(is_regional(rows[j]) for j in js):
                continue
            if len(js) != len(self.sides[s]):
                self._warn_once("split", "regional conditioning: the rows of one side run in more than one call (CFG batch); "
                                         "attention coupling is off for them, the composite alone blends the regions")
                continue
            ws = self.entry_weights([rows[j] for j in js], like, sigma)
            if ws is None:
                continue
            ws = [torch.as_tensor(w, dtype=torch.float32, device=x_in.device) for w in ws]
            ws = [w.reshape(1, 1, 1, 1).expand(1, 1, *x_in.shape[-2:]) if w.ndim == 0 else w for w in ws]
            den = sum(ws)
            ws = [torch.where(den > EPS, w / den.clamp_min(EPS), 1.0 / len(ws)) for w in ws]
            plans.append((js, ws))
        return plans

    def _shared_pooled(self, rows: list[Any], plans: list[tuple[list[int], list[torch.Tensor]]]) -> list[Any]:
        """Regional rows with the scene (unmasked) row's pooled vector, so every row of a side is modulated alike."""
        rows = list(rows)
        for js, _ in plans:
            scene = next((rows[j] for j in js if not is_regional(rows[j]) and rows[j].pooled is not None), None)
            if scene is None:
                continue
            for j in js:
                r = rows[j]
                if is_regional(r) and r.pooled is not None and tuple(r.pooled.shape) == tuple(scene.pooled.shape):
                    rows[j] = type(r)(cross_attn=r.cross_attn, pooled=scene.pooled, extras=r.extras)
        return rows

    def _coupled(self, call: Any, x_in: torch.Tensor, t: Any, sigma: Any, rows: list[Any], extra: Any) -> torch.Tensor:
        plans = self._plans(x_in, rows, sigma) if x_in.ndim == 4 else []
        if not plans:
            return call(x_in, t, sigma, rows, extra)
        text = min(int(r.cross_attn.shape[1]) for r in rows)
        coupler = Coupler(self.style, plans, x_in.shape[0] // len(rows), tuple(x_in.shape[-2:]), self.patch, text,
                          rows=len(rows))
        coupler.previous = call_site.set_hook(coupler)
        try:
            out = call(x_in, t, sigma, self._shared_pooled(rows, plans), extra)
        finally:
            call_site.set_hook(coupler.previous)
        self.coupled_calls += 1
        if coupler.hits == 0:
            self._warn_once("nohits", "regional conditioning: attention coupling found no image-token attention call in the "
                                      "network (the composite alone blends the regions)")
        return out

    def _without(self, silent: list[int], call: Any, x_in: torch.Tensor, t: Any, sigma: Any, rows: list[Any],
                 extra: Any) -> torch.Tensor:
        """The call without its zero-strength regional rows (they weigh nothing anywhere: their prediction is zeros), so
        a strength-0 region leaves the network's batch, and so the picture, as without it."""
        b = x_in.shape[0] // len(rows)
        keep = [j for j in range(len(rows)) if j not in silent]
        idx = torch.cat([torch.arange(j * b, (j + 1) * b) for j in keep]).to(x_in.device)
        ts = t.index_select(0, idx.to(t.device)) if torch.is_tensor(t) and t.ndim >= 1 and t.shape[0] == x_in.shape[0] else t
        part = self.model_call(call, x_in.index_select(0, idx), ts, sigma, [rows[j] for j in keep], extra)
        out = part.new_zeros((x_in.shape[0], *part.shape[1:]))
        out.index_copy_(0, idx.to(out.device), part)
        return out

    # ---- sampler hooks -------------------------------------------------------------------------------------------

    def _joint_weights(self, entries: list[Any], like: Any, sigma: Any) -> list[Any]:
        """The weights of a joint audio-video side: the picture parts weigh per cell, and a part without a picture (audio)
        hears each entry by its mean share of the frame."""
        from graft_core.sampling.state import PartState

        per_part: dict[str, list[Any]] = {}
        picture = None
        for k, v in like.items():
            if v.ndim >= 4:
                per_part[k] = [torch.as_tensor(w, dtype=torch.float32, device=v.device) for w in self.entry_weights(entries, v, sigma)]
                picture = picture or per_part[k]
        for k, v in like.items():
            if k not in per_part:
                if picture is None:
                    raise g.UserError("regional conditioning needs a latent with a picture")
                den = sum(picture).clamp_min(EPS)
                per_part[k] = [(w / den).mean().to(v.device) for w in picture]
        return [PartState({k: per_part[k][i] for k in like.keys()}) for i in range(len(entries))]

    def entry_weights(self, entries: list[Any], like: Any, sigma: Any) -> list[Any] | None:
        if not any(is_regional(e) for e in entries):
            return None
        if not torch.is_tensor(like):
            return self._joint_weights(entries, like, sigma)
        self.blended |= len(entries) > 1
        bases = [_weight(e, like) for e in entries]
        regional = [self.region_weight(e, like) if is_regional(e) else None for e in entries]
        cover: Any = 0.0
        for b, r in zip(bases, regional):
            if r is not None:
                cover = cover + r * b
        rest = (1.0 - cover).clamp(SCENE_SHARE, 1.0) if torch.is_tensor(cover) else max(SCENE_SHARE, 1.0 - cover)
        weights = [r * b if r is not None else b * rest for b, r in zip(bases, regional)]
        den = sum(weights)
        if not torch.is_tensor(den):
            return weights
        hole = den <= EPS
        if bool(hole.any()):
            full = [r is None or self.crop(e, tuple(like.shape), like.device) is None for e, r in zip(entries, regional)]
            if self.region is None and (len(entries) > 1 or not any(full)):  # in a tile the rest of the picture is elsewhere
                tell(self.info.ctx, "Part of the picture is in no prompt's area or mask"
                     + (", and the prompts share it" if any(full) else ", and nothing guides it")
                     + ". Add a prompt without an area for the rest (Combine conditioning).")
            if any(full):
                weights = [torch.where(hole, torch.as_tensor(b, dtype=torch.float32, device=like.device) * float(f), w)
                           for w, b, f in zip(weights, bases, full)]
        return weights

    def idle(self) -> str | None:
        """A prompt alone on its side is the whole side: its weights cancel out, unless the network saw only a crop."""
        if self.blended or self.crop_calls:
            return None
        return "a prompt without another one beside it covers the whole picture. Add one for the rest of the picture with Combine conditioning."

    def model_call(self, call: Any, x_in: torch.Tensor, t: Any, sigma: Any, rows: list[Any], extra: Any) -> torch.Tensor:
        silent = [j for j, r in enumerate(rows) if is_silent(r)]
        if silent and len(silent) < len(rows) and torch.is_tensor(x_in):
            return self._without(silent, call, x_in, t, sigma, rows, extra)
        if self.style is not None:
            return self._coupled(call, x_in, t, sigma, rows, extra)
        if self.no_crop or not torch.is_tensor(x_in) or x_in.ndim < 4 or (torch.is_tensor(t) and t.ndim > 1):
            return call(x_in, t, sigma, rows, extra)
        crops = [self.crop(r, tuple(x_in.shape), x_in.device) for r in rows]
        if all(c is None for c in crops):
            return call(x_in, t, sigma, rows, extra)
        b = x_in.shape[0] // max(1, len(rows))
        groups: dict[Crop | None, list[int]] = {}
        for j, c in enumerate(crops):
            groups.setdefault(c, []).append(j)
        try:
            parts = []
            for crop, js in groups.items():
                idx = torch.cat([torch.arange(j * b, (j + 1) * b) for j in js]).to(x_in.device)
                xs = x_in.index_select(0, idx)
                ts = t if not torch.is_tensor(t) or t.ndim == 0 else t.index_select(0, idx.to(t.device))
                if crop is not None:
                    xs = xs[..., crop[0] : crop[1], crop[2] : crop[3]]
                    self.crop_calls += 1
                parts.append((crop, js, call(xs, ts, sigma, [rows[j] for j in js], extra)))
        except (RuntimeError, g.UserError) as err:  # a spatial input the crop does not match: run uncropped (a real error raises again)
            if is_out_of_memory(err):
                raise
            self.no_crop = True
            self._weights.clear()
            self._crops.clear()
            self._log("regional conditioning: the network refused a cropped latent (%s); areas run on the whole latent from "
                      "here on, as weights only", str(err).splitlines()[0][:200])
            return call(x_in, t, sigma, rows, extra)
        first = parts[0][2]
        out = first.new_zeros((x_in.shape[0], first.shape[1], *x_in.shape[2:]))
        for crop, js, pred in parts:
            for k, j in enumerate(js):
                piece = pred[k * b : (k + 1) * b]
                if crop is None:
                    out[j * b : (j + 1) * b] = piece
                else:
                    out[j * b : (j + 1) * b, ..., crop[0] : crop[1], crop[2] : crop[3]] = piece
        return out


class Coupler:
    """The attention call-site hook of one coupled network call (`Regional._coupled`): after each attention call whose
    queries hold the latent's image tokens, the rows of each plan get the blend of their image-token outputs."""

    def __init__(self, style: str, plans: list[tuple[list[int], list[torch.Tensor]]], b: int, hw: tuple[int, int],
                 patch: int, text: int, rows: int):
        self.style, self.plans, self.b, self.patch, self.text = style, plans, b, patch, text
        self.total = b * rows
        self.h, self.w = hw
        self.previous: Any = None
        self.hits = 0
        self._maps: dict[tuple, list[torch.Tensor]] = {}
        grids, gh, gw = [], self.h, self.w
        for _ in range(6):  # UNet levels: each halves the side (rounded up)
            grids.append((gh, gw))
            gh, gw = (gh + 1) // 2, (gw + 1) // 2
        self.grids = {gh * gw: (gh, gw) for gh, gw in reversed(grids)}

    def image_part(self, sq: int, sk: int) -> tuple[slice, tuple[int, int]] | None:
        """The image tokens of an attention call's queries and their grid, or None (a call to leave alone)."""
        if self.style == "cross":
            grid = self.grids.get(sq)
            return None if sq == sk or grid is None else (slice(0, sq), grid)
        p = self.patch
        gh, gw = self.h // p, self.w // p
        n = gh * gw
        if sq != sk or n == 0:
            return None
        if self.style == "text_first":
            return (slice(self.text, self.text + n), (gh, gw)) if sq >= self.text + n else None
        return (slice(0, n), (gh, gw)) if sq >= n + max(1, self.text) else None

    def maps(self, grid: tuple[int, int], like: torch.Tensor) -> list[torch.Tensor]:
        """Each plan's weights on `grid`, `[1 or B, 1, S, 1]` in `like`'s dtype (area-averaged when coarser)."""
        key = (grid, like.dtype, str(like.device))
        cached = self._maps.get(key)
        if cached is None:
            cached = []
            for _, ws in self.plans:
                for w in ws:
                    w = w.reshape(-1, 1, self.h, self.w).to(like.device, torch.float32)
                    if grid != (self.h, self.w):
                        w = torch.nn.functional.adaptive_avg_pool2d(w, grid)
                    cached.append(w.reshape(w.shape[0], 1, -1, 1).to(like.dtype))
            self._maps[key] = cached
        return cached

    def __call__(self, q, k, v, *, mask, causal, scale, run, **said):
        if self.previous is not None:
            out = self.previous(q, k, v, mask=mask, causal=causal, scale=scale, run=run, **said)
        else:
            out = run(q, k, v, mask, causal, scale)
        part = self.image_part(int(q.shape[-2]), int(k.shape[-2]))
        if part is None or out.shape[0] != self.total:
            return out
        sl, grid = part
        maps = self.maps(grid, out)
        out = out.clone()
        b, at = self.b, 0
        for js, ws in self.plans:
            mixed = None
            for j, m in zip(js, maps[at : at + len(ws)]):
                piece = out[j * b : (j + 1) * b, :, sl] * m
                mixed = piece if mixed is None else mixed + piece
            at += len(ws)
            for j in js:
                out[j * b : (j + 1) * b, :, sl] = mixed
        self.hits += 1
        return out


def factory(info: Any, rows: list[Any]) -> Regional | None:
    return Regional(info, rows) if any(is_regional(r) for r in rows) else None


extensions.register_extension(REGIONAL, factory, title="The area or mask of a prompt")
