"""DFR (the LTX-2.5 keyframe canvas): one denoise pass with generated keyframe slots or pinned keyframes, the temporal x2
refine round tiled on keyframe seams, and the spatial epilogue's tiled pass.

Port of diffusers 0.43 (Apache-2.0) `pipelines/ltx2/pipeline_ltx2_dfr.py` (`prepare_latents`, `denoise`, `rebuild_epilogue_keyframes`) and
`pipeline_ltx2_dfr_temporal_refine.py` (the round and its audio window); the layout (segment grid, seam tiles, epilogue tiles,
token plans) is diffusers' `dfr_layout` itself. See SOURCE.md.

Everything here works in the sampler's latent space (VAE-normalised video `[B, 128, F, h, w]`, audio packed `[B, L, 128]`), the
space the shared sampler and the network use, so the pipelines' normalise / denormalise steps at their public boundary fall away.

The packed video sequence of a pass is `[base | keyframes | slots | reference]`: base tokens cover the canvas; frame conditions
at pixel 0 pin the first tokens, later ones and pinned keyframes are appended at their pixel time with their strength; slots are
one latent frame each at a single pixel frame, generated (strength 0, marked for the learned keyframe embedding); an IC-LoRA
reference is appended clean. Conditioning is applied in x0 space with each token's own noise level; the temporal rounds take
an ancestral Euler step (eta 0.5) and blend the conditioning again after it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import graft as g
import torch

from graft_core.toolkit.sampling import FLOW, SAMPLERS, PartState, main_of
from graft_ltx.dit.adapter import TIME_SCALE, keyframe_coords, pack_video, unpack_video

KIND = "graft.ltx.dfr_keyframes"
TEMPORAL, SPATIAL = 8, 32
DISTILLED = (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875)
STAGE2 = DISTILLED[5:]
ROUND = DISTILLED[4:]  # the temporal rounds skip the near-1.0 head of the schedule
ANCHOR_STRENGTH = 0.95  # seam keyframes carried between rounds, just short of clean
EPILOGUE_STRENGTH = 1.0  # rebuilt keyframes of the epilogue, pinned clean
ETA = 0.5
MAX_FPS, SNAP_ABOVE = 60.0, 30.0  # RoPE time snaps to 60 fps above 30 (the doubled playback rates only affect muxing)
AUDIO_RATE = 25.0  # audio latents per second (16 kHz, hop 160, x4)


def layout():
    from diffusers.pipelines.ltx2 import dfr_layout

    return dfr_layout


def conditioning_fps(fps: float) -> float:
    return MAX_FPS if fps > SNAP_ABOVE else float(fps)


def parse_sigmas(text: str) -> list[float]:
    try:
        out = [float(s) for s in str(text).replace(";", ",").split(",") if s.strip()]
    except ValueError as err:
        raise g.UserError(f"sigmas must be numbers separated by commas, got {text!r}") from err
    if out and out[-1] == 0.0:
        out = out[:-1]
    if not out or any(not 0.0 < s <= 1.0 for s in out) or any(b >= a for a, b in zip(out, out[1:])):
        raise g.UserError(f"sigmas must fall from at most 1 towards 0 (without the final 0), got {text!r}")
    return out


@g.opaque(KIND)
@dataclass(frozen=True)
class DfrKeyframes:
    """The DFR baton between passes: keyframe latents `[B, 128, K, h, w]` (normalised) at pixel `positions` of the canvas, the
    requested frame count on this canvas (the trim target), the stage-1 audio's length in seconds and the temporal rounds done."""

    latents: torch.Tensor
    positions: tuple[int, ...]
    frames: int
    seconds: float
    rounds: int = 0

    def to_bundle(self) -> tuple[dict[str, Any], dict[str, Any]]:
        return ({"latents": self.latents.contiguous()},
                {"positions": [int(p) for p in self.positions], "frames": int(self.frames), "seconds": float(self.seconds),
                 "rounds": int(self.rounds)})

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "DfrKeyframes":
        try:
            return cls(tensors["latents"], tuple(int(p) for p in meta["positions"]), int(meta["frames"]), float(meta["seconds"]),
                       int(meta.get("rounds", 0)))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("DFR keyframes need a latents tensor and positions / frames / seconds") from exc


@dataclass
class Canvas:
    x: torch.Tensor  # [B, S, C] float32, noised
    mask: torch.Tensor  # [B, S, 1] conditioning strength
    clean: torch.Tensor  # [B, S, C]
    coords: torch.Tensor  # [B, 3, S, 2]
    marks: torch.Tensor  # [B, S, 1] learned keyframe embedding (causal first frame, slots)
    slots: slice | None
    shape: tuple[int, int, int]  # latent F, h, w of the base grid


def prepare(net: Any, base: torch.Tensor, *, fps: float, noise_scale: float, generator: torch.Generator, device: torch.device,
            conditions: list[tuple[int, torch.Tensor, float, int]] = (), keyframes: list[tuple[int, torch.Tensor, float]] = (),
            slots: list[int] = (), slot_init: torch.Tensor | None = None, reference: torch.Tensor | None = None,
            reference_scale: int = 1) -> Canvas:
    """diffusers `LTX2DFRPipeline.prepare_latents` on normalised latents (patch size 1). `conditions`: (pixel frame, latent [1, C, f, h, w],
    strength, pixel frames); `keyframes`: (pixel frame, latent [B, C, 1, h, w], strength)."""
    dt = torch.float32
    b, _, f, h, w = base.shape
    x = pack_video(base.to(device, dt))
    mask = x.new_zeros((*x.shape[:2], 1))
    clean = torch.zeros_like(x)
    appended: list[tuple[torch.Tensor, torch.Tensor, float]] = []
    for pixel, lat, strength, pixels in conditions:
        lat = lat.to(device, dt)
        tokens = pack_video(lat).expand(b, -1, -1)
        if int(pixel) == 0:
            n = tokens.shape[1]
            mask[:, :n] = float(strength)
            clean[:, :n] = tokens
            continue
        appended.append((tokens, keyframe_coords(*lat.shape[2:], int(pixel), int(pixels), fps, device), float(strength)))
    for pixel, lat, strength in keyframes:
        lat = lat.to(device, dt)
        appended.append((pack_video(lat), keyframe_coords(*lat.shape[2:], int(pixel), 1, fps, device), float(strength)))
    per = h * w
    marks = torch.zeros_like(mask)
    marks[:, :per] = 1.0
    extra_coords = []
    for tokens, coords, strength in appended:
        x = torch.cat([x, torch.zeros_like(tokens)], dim=1)
        clean = torch.cat([clean, tokens], dim=1)
        mask = torch.cat([mask, mask.new_full((b, tokens.shape[1], 1), strength)], dim=1)
        marks = torch.cat([marks, marks.new_zeros((b, tokens.shape[1], 1))], dim=1)
        extra_coords.append(coords)
    slot_slice = None
    if slots:
        if slot_init is None:
            st = x.new_zeros((b, per * len(slots), x.shape[2]))
        else:
            st = torch.cat([pack_video(slot_init[:, :, i : i + 1].to(device, dt)) for i in range(slot_init.shape[2])], dim=1)
        slot_slice = slice(x.shape[1], x.shape[1] + st.shape[1])
        x = torch.cat([x, st], dim=1)
        clean = torch.cat([clean, torch.zeros_like(st)], dim=1)
        mask = torch.cat([mask, mask.new_zeros((b, st.shape[1], 1))], dim=1)
        marks = torch.cat([marks, marks.new_ones((b, st.shape[1], 1))], dim=1)
        extra_coords.extend(keyframe_coords(1, h, w, int(p), 1, fps, device) for p in slots)
    if reference is not None:
        ref = reference.to(device, dt)
        tokens = pack_video(ref)
        coords = net.rope.prepare_video_coords(batch_size=1, num_frames=ref.shape[2], height=ref.shape[3], width=ref.shape[4],
                                               device=device, fps=fps)
        coords[:, 1:, :, :] = coords[:, 1:, :, :] * reference_scale
        x = torch.cat([x, torch.zeros_like(tokens)], dim=1)
        clean = torch.cat([clean, tokens], dim=1)
        mask = torch.cat([mask, mask.new_ones((b, tokens.shape[1], 1))], dim=1)
        marks = torch.cat([marks, marks.new_zeros((b, tokens.shape[1], 1))], dim=1)
        extra_coords.append(coords)
    coords = net.rope.prepare_video_coords(b, f, h, w, device, fps=fps)
    if extra_coords:
        coords = torch.cat([coords, torch.cat(extra_coords, dim=2).expand(b, -1, -1, -1)], dim=2)
    noise = torch.randn(x.shape, generator=generator, dtype=dt).to(device)
    x = noise * noise_scale + x * (1 - noise_scale)
    x = clean * mask + x * (1 - mask)
    return Canvas(x, mask, clean, coords, marks, slot_slice, (f, h, w))


class _Passes:
    """The network over a canvas as the samplers call it, `(state, sigma) -> x0`: the packed video and audio (`PartState`), or the video alone
    when the audio stands still. Every token has its own noise level, `sigma (1 - strength)`, and the conditioning is mixed into x0. `plan`
    (token plans) runs one network call per tile and blends."""

    def __init__(self, net: Any, cv: Canvas, context: tuple[torch.Tensor, torch.Tensor], fps: float, still: torch.Tensor | None, n_audio: int,
                 dtype: torch.dtype, plan: list | None):
        dev, b = cv.x.device, cv.x.shape[0]
        self.net, self.cv, self.still, self.dtype, self.plan = net, cv, still, dtype, plan
        self.fixed = {"encoder_hidden_states": context[0].to(dev, dtype).expand(b, -1, -1), "audio_encoder_hidden_states": context[1].to(dev, dtype).expand(b, -1, -1),
                      "fps": fps, "audio_num_frames": n_audio, "audio_coords": net.audio_rope.prepare_audio_coords(b, n_audio, dev),
                      "use_cross_timestep": True, "return_dict": False}

    def hold(self, x: torch.Tensor) -> torch.Tensor:
        """The conditioning mixed into a video sequence, each token by its strength."""
        return x * (1 - self.cv.mask) + self.cv.clean.float() * self.cv.mask

    def __call__(self, state: Any, sigma: Any) -> Any:
        cv = self.cv
        x, audio = (state, self.still) if self.still is not None else (state["video"], state["audio"])
        sigma = main_of(sigma)
        t = (sigma * TIME_SCALE).expand(x.shape[0])
        video_t = t.unsqueeze(-1) * (1 - cv.mask.squeeze(-1))
        audio_t = torch.zeros_like(t) if self.still is not None else t
        kw = {**self.fixed, "audio_timestep": audio_t, "sigma": t, "audio_sigma": audio_t}
        heard = audio.to(self.dtype)
        if self.plan is None:
            pred, pred_audio = self.net(hidden_states=x.to(self.dtype), audio_hidden_states=heard, timestep=video_t, video_keyframes_mask=cv.marks,
                                        video_coords=cv.coords, **kw)
        else:
            # blending the velocity equals blending x0 (affine in v, same latents and per-token sigma, weights sum to one)
            pred, pred_audio = torch.zeros_like(x), None
            for tile in self.plan:
                keep = tile.keep
                tp, ta = self.net(hidden_states=x[:, keep].to(self.dtype), audio_hidden_states=heard, timestep=video_t[:, keep],
                                  video_keyframes_mask=cv.marks[:, keep], video_coords=tile.coords, **kw)
                pred.index_add_(1, keep, tp.float() * tile.weights.to(torch.float32).view(1, -1, 1))
                if ta is not None:
                    part = ta.float() / len(self.plan)
                    pred_audio = part if pred_audio is None else pred_audio + part
        x0 = self.hold(x - pred.float() * (video_t / TIME_SCALE).unsqueeze(-1))
        return x0 if self.still is not None else PartState({"video": x0, "audio": audio - pred_audio.float() * sigma})


class _Draws:
    """The noise of the ancestral steps, from the round's own generator."""

    def __init__(self, generator: torch.Generator, like: torch.Tensor):
        self.generator, self.like = generator, like

    def ancestral(self) -> torch.Tensor:
        return torch.randn(self.like.shape, generator=self.generator, dtype=torch.float32).to(self.like.device)


def denoise(net: Any, cv: Canvas, *, context: tuple[torch.Tensor, torch.Tensor], sigmas: list[float], fps: float, audio: torch.Tensor,
            dtype: torch.dtype, freeze_audio: bool = False, plan: list | None = None, eta: float = 0.0,
            generator: torch.Generator | None = None, step: Callable[[int, Any], None] | None = None,
            step_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """diffusers `LTX2DFRPipeline.denoise` on the shared samplers: returns the packed video sequence and the packed audio. eta > 0 (the temporal
    rounds, whose audio stands still) takes the ancestral step and blends the conditioning again after it."""
    if eta > 0.0 and not freeze_audio:
        raise ValueError("the ancestral rounds keep the audio as it is")
    passes = _Passes(net, cv, context, fps, audio if freeze_audio else None, audio.shape[1], dtype, plan)
    schedule = torch.tensor([*sigmas, 0.0], dtype=torch.float32, device=cv.x.device)
    tell = None if step is None else lambda i, _x, _x0: step(step_offset + i, None)
    if eta > 0.0:
        return SAMPLERS["euler_ancestral"](passes, cv.x, schedule, noise=_Draws(generator, cv.x), callback=tell, space=FLOW, eta=eta, mixed=True,
                                           settle=passes.hold), audio
    out = SAMPLERS["euler"](passes, cv.x if freeze_audio else PartState({"video": cv.x, "audio": audio}), schedule, callback=tell, space=FLOW)
    return (out, audio) if freeze_audio else (out["video"], out["audio"])


def split(cv: Canvas, x: torch.Tensor, n_slots: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The packed sequence -> the canvas video `[B, C, F, h, w]` and the slot latents `[B, C, K, h, w]`."""
    f, h, w = cv.shape
    video = unpack_video(x[:, : f * h * w], f, h, w)
    slots = unpack_video(x[:, cv.slots], n_slots, h, w) if cv.slots is not None and n_slots else None
    return video, slots


def audio_window(audio: torch.Tensor, pixel_start: int, tile_frames: int, playback_fps: float, source_seconds: float,
                 cond_fps: float) -> torch.Tensor:
    """The frozen stage-1 audio `[B, L, 128]` cut to a tile's wall-clock window and resampled to the tile's token count
    (diffusers `_audio_window_for_tile`)."""
    src = audio.shape[1]
    n = round(tile_frames / cond_fps * AUDIO_RATE)
    start = pixel_start / playback_fps / source_seconds * src
    span = tile_frames / playback_fps / source_seconds * src
    pos = start + (span / n) * torch.arange(n, device=audio.device, dtype=torch.float32)
    pos = pos.clamp(0, src - 1)
    low = pos.floor().long()
    high = (low + 1).clamp(max=src - 1)
    weight = (pos - low).to(audio.dtype).view(1, -1, 1)
    return audio[:, low] * (1 - weight) + audio[:, high] * weight


def temporal_round(net: Any, upsampled: torch.Tensor, state: DfrKeyframes, *, context: tuple[torch.Tensor, torch.Tensor], audio: torch.Tensor,
                   fps: float, seed: int, dtype: torch.dtype, conditions: list[tuple[int, torch.Tensor, float, int]] = (),
                   sigmas: list[float] = ROUND, eta: float = ETA, step: Callable | None = None) -> tuple[torch.Tensor, DfrKeyframes]:
    """One temporal refine round on a canvas already doubled in time by the temporal upscaler (`upsampled` `[B, C, 2F - 1, h, w]`
    of an input canvas of F latent frames at `fps`): seam tiles, each denoised with its anchors at 0.95, its mid-segment slots and
    the stage-1 audio window frozen, stitched by dropping each later tile's lead-in; the carry keyframes are merged.
    `conditions` are placed by pixel frame on the original request (scaled by 2 ** round here)."""
    lay = layout()
    dev = upsampled.device
    lf, h, w = upsampled.shape[2:]
    n_in = (lf + 1) // 2
    frames_in = (n_in - 1) * TEMPORAL + 1
    canvas = 2 * (frames_in - 1) + 1
    if (canvas - 1) // TEMPORAL + 1 != lf:
        raise g.UserError(f"the temporal round needs the canvas doubled in time (2F - 1 latent frames), got {lf}")
    playback = 2.0 * fps
    cond_fps = conditioning_fps(playback)
    seams = [2 * p for p in state.positions]
    rnd = state.rounds + 1
    tiles = lay.temporal_tile_plan(seams, canvas, 2**rnd, TEMPORAL)
    scale = 2**rnd
    gen = torch.Generator().manual_seed(int(seed))
    carry_in = state.latents.to(dev, torch.float32)
    index = {seam: i for i, seam in enumerate(seams)}
    out_tiles, slot_pos, slot_lat = [], [], []
    for ti, tile in enumerate(tiles):
        tile_frames = (tile.interval.end - tile.interval.start - 1) * TEMPORAL + 1
        tile_video = upsampled[:, :, tile.interval.start : tile.interval.end]
        tile_cond = [(p * scale - tile.pixel_start, lat, s, n) for p, lat, s, n in conditions if tile.pixel_start <= p * scale <= tile.pixel_end]
        anchors = [(p - tile.pixel_start, carry_in[:, :, index[p] : index[p] + 1], ANCHOR_STRENGTH) for p in tile.anchors]
        local = [p - tile.pixel_start for p in tile.slots]
        seeds = [min(round(p / TEMPORAL), tile_video.shape[2] - 1) for p in local]
        init = torch.cat([tile_video[:, :, i : i + 1] for i in seeds], dim=2) if seeds else None
        cv = prepare(net, tile_video, fps=cond_fps, noise_scale=sigmas[0], generator=gen, device=dev, conditions=tile_cond,
                     keyframes=anchors, slots=local, slot_init=init)
        anc = torch.Generator().manual_seed(int(seed) + 1000 * rnd + ti)
        window = audio_window(audio, tile.pixel_start, tile_frames, playback, state.seconds, cond_fps)
        x, _ = denoise(net, cv, context=context, sigmas=list(sigmas), fps=cond_fps, audio=window, dtype=dtype, freeze_audio=True, eta=eta,
                       generator=anc, step=step, step_offset=ti * len(sigmas))
        video, slots = split(cv, x, len(local))
        out_tiles.append(video)
        if slots is not None:
            slot_pos.extend(tile.slots)
            slot_lat.append(slots)
    video = torch.cat([v[:, :, t.interval.left_ramp :] for v, t in zip(out_tiles, tiles)], dim=2)
    if video.shape[2] != lf:
        raise RuntimeError(f"stitched round {rnd} has {video.shape[2]} latent frames, expected {lf}")
    carry = {p: carry_in[:, :, i : i + 1] for i, p in enumerate(seams)}
    if slot_lat:
        allslots = torch.cat(slot_lat, dim=2)
        first: dict[int, int] = {}
        for i, p in enumerate(slot_pos):
            first.setdefault(p, i)
        for p, i in first.items():
            carry[p] = allslots[:, :, i : i + 1]
    positions = sorted(carry)
    latents = torch.cat([carry[p] for p in positions], dim=2)
    return video, DfrKeyframes(latents, tuple(positions), 2 * (state.frames - 1) + 1, state.seconds, rnd)


def epilogue_plan(cv: Canvas, frame_tiles: int, positions: tuple[int, ...]) -> list:
    """The spatial epilogue's token plans: height and width in two with 12 cells of overlap, time in `frame_tiles` cut on the
    keyframe seams (`epilogue_tiles` / `video_tile_plan`)."""
    lay = layout()
    f, h, w = cv.shape
    seams = [p // TEMPORAL for p in positions if p % TEMPORAL == 0]
    tiles = lay.epilogue_tiles((f, h, w), int(frame_tiles), seams)
    return lay.video_tile_plan(tiles, cv.coords, f, h, w)


def trim(frames: int) -> int:
    """Latent frames that cover `frames` pixel frames (diffusers `trim_canvas`)."""
    return (int(frames) - 1) // TEMPORAL + 1
