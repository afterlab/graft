"""The MiniMax H3 network call (NetworkAdapter over a joint audio-video latent): one packed sequence per conditioning entry.

`[text | keyframe rows | audio rows | generated video rows]` (diffusers `MiniMaxH3PrepareLayoutStep.build_packed_sequence`):

- text: the entry's states with their modality tags (a keyframe's vision block is tagged video), row i at rotary (i, 0, 0);
- keyframes (FL2VA): the entry's references (`conditioning.references`, desc "keyframe first" / "keyframe last"), one latent
  frame each at the canvas size, noised to t = 0.999 with a fixed seeded noise and held at max(t, 0.999); rotary time =
  the text length (first) or the time of the last generated latent frame (last);
- audio: the latent's audio part [B, 64, L] as 2L rows of 32 (left channel's L rows, then the right's), rotary time
  text length + i, width pinned to the first (left) and last (right) value of the video's width axis, tag audio;
- video: the latent's video part patchified (1, 2, 2), frame-major, rotary time from the text length with the
  non-uniform spacing 5/3 x (1, 4, 4, 4, 4), (h, w) as H3-Image.

Every row carries the index of its timestep among the call's distinct ones: video rows (and the text) t_video = 1 -
sigma_video, audio rows t_audio = 1 - sigma_audio (the two parts have their own schedules: video shift 12, audio 3),
keyframe rows max(t_video, 0.999). The network predicts the data-ward velocity (x0 = x + sigma v); Graft's flow
convention is x0 = x - sigma v, so both parts' predictions are returned negated.

Ref2VA (references described `ref image` / `ref video` / `ref audio` / `ref video sound`, `ref2va.py`) packs
`[text | keyframe rows | reference video rows | reference audio rows | target audio | generated video rows]` instead (keyframes,
"keyframe first" / "keyframe last", only with frame guides: rotary time from the generated clip's origin, as FL2VA's from the text), with the
positions and row timesteps of `ref2va.positions` / `ref2va.row_timesteps`; visual references are noised to t = 0.999 with
a fixed seeded noise (as keyframes), reference sound rows ride clean. The audio prediction returned is the generated
rows'. Ref2VA runs on its own checkpoint (the `ref2va` file); a file named for FL2VA logs a warning once.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch

from graft_core import patches
from graft_core.conditioning import references
from graft_core.families.h3 import config as C
from graft_core.families.minimax_dit.network import AUDIO_TAG, IMAGE_TAG, TEXT_TAG, in_pieces
from graft_core.sampling.models import compute_dtype

LOG = logging.getLogger(__name__)
TAGS_KEY = "token_tags"  # an entry's per-token modality tags (LongTensor [L]); absent: every token is text
ANCHORS = ("first", "last")
REF2VA_DESCS = ("ref image", "ref video", "ref audio", "ref video sound")  # ref2va.REF_DESCS (kept here: no import cycle)
VIDEO, AUDIO = "video", "audio"


def patchify(x: torch.Tensor) -> torch.Tensor:
    """[B, C, T, h, w] -> [B, T (h/2)(w/2), C*4] rows, frame-major then row-major, features (c, ph, pw)."""
    b, c, t, h, w = x.shape
    p = C.PATCH
    return x.reshape(b, c, t, h // p, p, w // p, p).permute(0, 2, 3, 5, 1, 4, 6).reshape(b, t * (h // p) * (w // p), c * p * p)


def unpatchify(rows: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
    b, _, f = rows.shape
    p = C.PATCH
    c = f // (p * p)
    return rows.reshape(b, t, h // p, w // p, c, p, p).permute(0, 4, 1, 2, 5, 3, 6).reshape(b, c, t, h, w)


def audio_rows(x: torch.Tensor) -> torch.Tensor:
    """[B, 64, L] (channels 0-31 left, 32-63 right) -> [B, 2L, 32] channel-major rows."""
    b, _, n = x.shape
    return x.reshape(b, C.STEREO, -1, n).permute(0, 1, 3, 2).reshape(b, C.STEREO * n, -1)


def audio_latent(rows: torch.Tensor) -> torch.Tensor:
    b, r, c = rows.shape
    return rows.reshape(b, C.STEREO, r // C.STEREO, c).permute(0, 1, 3, 2).reshape(b, C.STEREO * c, r // C.STEREO)


def _axis(dim: int, sqrt_area: float) -> np.ndarray:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    return np.linspace(left, left + ratio, dim // C.PATCH, endpoint=False) * C.ROPE_SPATIAL_SCALE


def frame_grid(h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(h, w) rotary coordinates [h/2 * w/2, 2] of one latent frame of h x w, and its width axis (float64)."""
    sq = float(np.sqrt(h * w))
    ww = torch.from_numpy(_axis(w, sq))
    hh, wg = torch.meshgrid(torch.from_numpy(_axis(h, sq)), ww, indexing="ij")
    return torch.stack([hh.reshape(-1), wg.reshape(-1)], dim=-1), ww


def frame_times(frames: int, origin: float) -> torch.Tensor:
    """Rotary time of every latent frame from `origin`: steps of 5/3 x (1, 4, 4, 4, 4)."""
    n = len(C.ROPE_FRAMES_PER_LATENT)
    spans = torch.tensor([C.ROPE_FRAME_RESCALE * C.ROPE_FRAMES_PER_LATENT[i % n] for i in range(frames)], dtype=torch.float64)
    return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def last_anchor_time(frames: int, text_len: int) -> float:
    """Rotary time of a "last" keyframe (the reference's numpy pairwise sum, kept as released)."""
    n = len(C.ROPE_FRAMES_PER_LATENT)
    spans = np.ones(frames, dtype=np.float64) * C.ROPE_FRAME_RESCALE
    for k in range(n):
        spans[k::n] *= C.ROPE_FRAMES_PER_LATENT[k]
    return float(text_len) + float(spans.sum()) - C.ROPE_FRAME_RESCALE


def positions(text_len: int, frames: int, h: int, w: int, n_audio: int, anchors: tuple[str, ...] = ()) -> torch.Tensor:
    """[S, 3] float64 positions of [text | one frame per anchor | 2 x n_audio audio rows | frames video frames]."""
    grid, width = frame_grid(h, w)
    per = grid.shape[0]
    out = [torch.zeros(text_len, 3, dtype=torch.float64)]
    out[0][:, 0] = torch.arange(text_len, dtype=torch.float64)
    for anchor in anchors:
        if anchor not in ANCHORS:
            raise ValueError(f"a MiniMax H3 keyframe is anchored 'first' or 'last', got {anchor!r}")
        p = torch.empty(per, 3, dtype=torch.float64)
        p[:, 0] = float(text_len) if anchor == "first" else last_anchor_time(frames, text_len)
        p[:, 1:] = grid
        out.append(p)
    a = torch.zeros(C.STEREO * n_audio, 3, dtype=torch.float64)
    a[:, 0] = (float(text_len) + torch.arange(n_audio, dtype=torch.float64)).repeat(C.STEREO)
    a[:n_audio, 2], a[n_audio:, 2] = float(width[0]), float(width[-1])
    out.append(a)
    v = torch.empty(frames, per, 3, dtype=torch.float64)
    v[:, :, 0] = frame_times(frames, float(text_len))[:, None]
    v[:, :, 1:] = grid[None]
    out.append(v.reshape(-1, 3))
    return torch.cat(out)


def row_timesteps(text_len: int, n_cond: int, n_audio_rows: int, n_video: int, t_video: float, t_audio: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The distinct timesteps (sorted) and every row's index into them, in packed order."""
    row_t = torch.full((text_len + n_cond + n_audio_rows + n_video,), float(t_video), dtype=torch.float32)
    row_t[text_len:text_len + n_cond] = max(float(t_video), C.KEYFRAME_T)
    row_t[text_len + n_cond:text_len + n_cond + n_audio_rows] = float(t_audio)
    return torch.unique(row_t, sorted=True, return_inverse=True)


def anchor_of(ref: references.Reference) -> str:
    desc = (ref.desc or "").strip().lower()
    for anchor in ANCHORS:
        if desc.endswith(anchor):
            return anchor
    raise ValueError(f"a MiniMax H3 keyframe reference is described 'keyframe first' or 'keyframe last', got {ref.desc!r}")


def keyframe_noise(latent: torch.Tensor, index: int) -> torch.Tensor:
    """The fixed noise a keyframe is noised with (seeded per keyframe position, the same at every step)."""
    gen = torch.Generator().manual_seed(1000 + index)
    return torch.randn(latent.shape, generator=gen, dtype=torch.float32)


WINDOW_KEY = "h3_window_attention"  # descriptor block {window, anchor_stride} (MiniMax H3 relay hires)
PIECES_KEY = "h3_in_pieces"  # descriptor flag: the wide layers run in pieces at any length (MiniMax H3 relay hires)


def window_plan(frames: int, window: int, anchor_stride: int) -> list[tuple[int, int, list[tuple[int, int]]]]:
    """The temporal windows of the generated video's attention (ComfyUI-H3-RelayHires `_Window`, MIT, adapted): chunks of
    `window` latent frames as queries, each with the frames up to `window` on either side and every `anchor_stride`-th frame
    outside them as keys, as (first query frame, end query frame, key frame ranges)."""
    out = []
    for f0 in range(0, frames, window):
        f1 = min(frames, f0 + window)
        lo, hi = max(0, f0 - window), min(frames, f1 + window)
        keys = [(lo, hi)]
        if anchor_stride > 0:
            keys += [(f, f + 1) for f in range(0, frames, anchor_stride) if f < lo or f >= hi]
        out.append((f0, f1, keys))
    return out


@contextmanager
def windowed(spec: dict[str, Any], frames: int, per_frame: int):
    """Attention of the generated video rows (the last `frames * per_frame` of the sequence) in temporal windows while
    `spec["window"]` > 0: every other row, and every row as a key, stays dense. Without a window nothing changes."""
    from graft_core.components import attention

    window = int(spec.get("window") or 0)
    if window <= 0 or frames <= window:
        yield
        return
    plan = window_plan(frames, window, int(spec.get("anchor_stride") or 0))
    n_video = frames * per_frame
    previous = None

    def dense(q, k, v, mask=None, causal=False, scale=None):
        mine = attention.set_hook(previous)
        try:
            return attention.attention(q, k, v, mask=mask, causal=causal, scale=scale)
        finally:
            attention.set_hook(mine)

    def hook(q, k, v, *, mask=None, causal=False, scale=None, run=None, **_):
        s = q.shape[2]
        if mask is not None or causal or k.shape[2] != s or s < n_video:
            return dense(q, k, v, mask, causal, scale)
        start = s - n_video
        outs = [dense(q[:, :, :start], k, v, scale=scale)] if start else []
        for f0, f1, spans in plan:
            sel = [slice(0, start)] + [slice(start + a * per_frame, start + b * per_frame) for a, b in spans]
            ks = torch.cat([k[:, :, x] for x in sel], dim=2)
            vs = torch.cat([v[:, :, x] for x in sel], dim=2)
            outs.append(dense(q[:, :, start + f0 * per_frame:start + f1 * per_frame], ks, vs, scale=scale))
            del ks, vs
        return torch.cat(outs, dim=2)

    previous = attention.set_hook(hook)
    try:
        yield
    finally:
        attention.set_hook(previous)


def _sigma(t: Any) -> float:
    return float(t.reshape(-1)[0]) if torch.is_tensor(t) else float(t)


class H3Adapter:
    reads = ()

    def __init__(self, module: torch.nn.Module, device: torch.device, descriptor: dict[str, Any]):
        self.module, self.device = module, device
        self.dtype = compute_dtype("flow", module, descriptor)
        module.compute_dtype = self.dtype
        self._keys: dict[tuple, torch.Tensor] = {}
        self.variant = str(descriptor.get("variant") or "")
        self._warned = False
        self.window = dict(descriptor.get(WINDOW_KEY) or {})
        self.pieces = bool(descriptor.get(PIECES_KEY))

    def _noised(self, src: torch.Tensor, i: int) -> torch.Tensor:
        """A visual condition latent ([1, 24, h, w] or [1, 24, T, h, w]) as 5-D, noised to t = 0.999 with the fixed noise of
        position `i` (cached per source tensor)."""
        key = (id(src), i, tuple(src.shape))
        noised = self._keys.get(key)
        if noised is None:
            lat = src[:1].float().cpu()
            lat = lat.unsqueeze(2) if lat.ndim == 4 else lat
            t = torch.tensor(C.KEYFRAME_T, dtype=torch.float32)
            noised = t * lat + (1.0 - t) * keyframe_noise(lat, i)
            self._keys[key] = noised
        return noised

    def _ref2va(self, refs: list[references.Reference]) -> tuple[torch.Tensor | None, torch.Tensor | None, list[Any]]:
        """(reference video rows [1, Nv, 96], reference sound rows [1, Na, 32], layout blocks) in packed order."""
        from graft_core.families.h3 import ref2va as R

        if self.variant and self.variant != "ref2va" and not self._warned:
            LOG.warning("MiniMax H3 Ref2VA references on a %s checkpoint: Ref2VA has its own transformer file (the ref2va one)", self.variant)
            self._warned = True
        blocks = R.blocks_of([r.desc for r in refs], [r.latent for r in refs])
        vis, snd = [], []
        for i, (ref, block) in enumerate(zip(refs, blocks)):
            if block.kind in ("image", "video"):
                vis.append(patchify(self._noised(ref.latent, i)))
            else:
                snd.append(audio_rows(ref.latent[:1].float().cpu()))
        return (torch.cat(vis, dim=1) if vis else None), (torch.cat(snd, dim=1) if snd else None), blocks

    def _keyframes(self, refs: list[references.Reference], h: int, w: int, start: int = 0) -> tuple[torch.Tensor | None, tuple[str, ...]]:
        """Keyframe rows and anchors; the fixed noise of keyframe i is that of position start + i (Ref2VA: after its references,
        whose noise stays as without keyframes)."""
        if not refs:
            return None, ()
        rows, anchors = [], []
        for i, ref in enumerate(refs, start):
            lat = ref.latent.float()
            lat = lat.unsqueeze(2) if lat.ndim == 4 else lat
            if lat.ndim != 5 or lat.shape[1] != C.LATENT_CHANNELS or lat.shape[2] != 1 or tuple(lat.shape[-2:]) != (h, w):
                raise ValueError(f"a MiniMax H3 keyframe is one latent frame [1, 24, 1, {h}, {w}] at the clip's size, got {tuple(lat.shape)}")
            rows.append(patchify(self._noised(ref.latent, i)))
            anchors.append(anchor_of(ref))
        if len(set(anchors)) != len(anchors):
            raise ValueError(f"MiniMax H3 takes at most one first and one last keyframe, got {anchors}")
        return torch.cat(rows, dim=1), tuple(anchors)

    def __call__(self, x_in: Any, t: Any, entries: list[Any], extra: dict[str, Any] | None = None) -> dict[str, torch.Tensor]:
        video, audio = x_in[VIDEO], x_in[AUDIO]
        nb, c, frames, h, w = video.shape
        if h % C.PATCH or w % C.PATCH:
            raise ValueError(f"MiniMax H3 latents need even sides (video a multiple of 32 pixels), got {w * C.SPATIAL}x{h * C.SPATIAL}")
        b = nb // len(entries)
        t_video, t_audio = 1.0 - _sigma(t[VIDEO]), 1.0 - _sigma(t[AUDIO])
        dev = self.device
        n_audio = int(audio.shape[-1])
        outs_v, outs_a = [], []
        for i, entry in enumerate(entries):
            text = entry.cross_attn
            text = (text.expand(b, *text.shape[1:]) if text.shape[0] == 1 else text[:b]).to(dev, self.dtype)
            length = text.shape[1]
            tags = (entry.extras or {}).get(TAGS_KEY)
            text_tags = torch.full((length,), TEXT_TAG, dtype=torch.long) if tags is None else torch.as_tensor(tags, dtype=torch.long).reshape(-1)
            if text_tags.numel() != length:
                raise ValueError(f"the conditioning has {length} tokens but {text_tags.numel()} modality tags")
            refs = references.of(entry)
            target = patchify(video[i * b:(i + 1) * b].float())
            sound = audio_rows(audio[i * b:(i + 1) * b].float())
            n_target_audio = sound.shape[1]
            if any(r.desc in REF2VA_DESCS for r in refs):
                from graft_core.families.h3 import ref2va as R

                given = [r for r in refs if r.desc in REF2VA_DESCS]
                cond, ref_sound, blocks = self._ref2va(given)
                keys, anchors = self._keyframes([r for r in refs if r.desc not in REF2VA_DESCS], h, w, start=len(given))
                if keys is not None:
                    cond = keys if cond is None else torch.cat([keys, cond], dim=1)
                pos, n_cond, n_ref_audio = R.positions(length, blocks, frames, h, w, n_audio, anchors)
                if ref_sound is not None:
                    sound = torch.cat([ref_sound.expand(b, -1, -1).to(sound), sound], dim=1)
                uniq, index = R.row_timesteps(length, n_cond, n_ref_audio, n_target_audio, target.shape[1], t_video, t_audio)
            else:
                cond, anchors = self._keyframes(refs, h, w)
                n_cond = 0 if cond is None else cond.shape[1]
                uniq, index = row_timesteps(length, n_cond, sound.shape[1], target.shape[1], t_video, t_audio)
                pos = positions(length, frames, h, w, n_audio, anchors)
            rows = target if cond is None else torch.cat([cond.expand(b, -1, -1).to(target), target], dim=1)
            tags_all = torch.cat([text_tags, torch.full((n_cond,), IMAGE_TAG, dtype=torch.long),
                                  torch.full((sound.shape[1],), AUDIO_TAG, dtype=torch.long),
                                  torch.full((target.shape[1],), IMAGE_TAG, dtype=torch.long)])
            pctx = patches.PatchContext(t=t, entries=[entry], extras={"latent_shape": (b, c, frames, h, w), "audio_shape": tuple(audio.shape)})
            with in_pieces(self.pieces), windowed(self.window, frames, (h // C.PATCH) * (w // C.PATCH)):
                v, a = self.module(rows.to(dev), text, uniq.to(dev), index.to(dev), tags_all.to(dev), pos.to(dev), out_rows=target.shape[1],
                                   patch_ctx=pctx, audio=sound.to(dev), condition_rows=n_cond)
            outs_v.append(-unpatchify(v.float(), frames, h, w))
            outs_a.append(-audio_latent(a[:, -n_target_audio:].float()))
        return {VIDEO: torch.cat(outs_v), AUDIO: torch.cat(outs_a)}
