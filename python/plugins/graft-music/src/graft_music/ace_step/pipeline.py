"""ACE-Step 1.5 generation: inputs -> conditioning -> flow sampling -> latents, as upstream's handler does it
(`acestep/core/generation/handler/*`, MIT): task instructions and metas, source / target latents with silence
padding (at least 128 frames), chunk masks, repaint regions, cover hints through the 5 Hz bottleneck, the reference
timbre, then the turbo (CFG-distilled) or base (CFG with APG / ADG) sampler with repaint injection, boundary blend
and DCW. Everything here works on `[B, T, 64]` latents at 25 frames per second.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F

from graft_music.ace_step import text as T
from graft_music.ace_step.vae import HOP, SAMPLE_RATE

FPS = SAMPLE_RATE / HOP  # 25 latent frames per second
MIN_FRAMES = 128
REF_FRAMES = 750  # 30 s of reference audio


@dataclass
class Request:
    task: str = "text2music"
    caption: str = ""
    lyrics: str = ""
    language: str = "en"
    bpm: int | None = None
    keyscale: str = ""
    time_signature: str = ""
    duration: float | None = 30.0
    track: str = ""
    complete_tracks: list[str] = field(default_factory=list)
    src: torch.Tensor | None = None  # [2, S] at 48 kHz
    ref: torch.Tensor | None = None  # [2, S] at 48 kHz
    codes: list[int] | None = None  # 5 Hz audio codes
    repaint_start: float = 0.0
    repaint_end: float | None = None
    repaint_mode: str = "balanced"
    repaint_strength: float = 0.5
    chunk_mask_mode: str = "auto"
    cover_strength: float = 1.0
    cover_noise: float = 0.0
    steps: int = 8
    shift: float = 3.0
    guidance: float = 7.0
    guidance_mode: str = "apg"  # apg | adg | cfg
    cfg_start: float = 0.0
    cfg_end: float = 1.0
    method: str = "ode"
    sampler: str = "euler"
    dcw: bool | None = None
    seed: int = 0
    batch: int = 1


@dataclass
class Prepared:
    src_latents: torch.Tensor  # [B, T, 64]
    target_latents: torch.Tensor
    chunk: torch.Tensor  # [B, T] float 0/1
    is_cover: torch.Tensor  # [B] bool
    repaint_mask: torch.Tensor | None  # [B, T] bool, True = generate
    hints: torch.Tensor | None  # [B, T, 64] 25 Hz hints decoded from audio codes
    target_samples: int
    src_wave: torch.Tensor | None  # [2, S] padded source (repaint splice)
    repaint_seconds: tuple[float, float] | None
    metas: str
    caption: str
    lyrics: str
    language: str
    instruction: str


def repaint_config(mode: str, strength: float) -> tuple[float, int, float]:
    """(injection ratio, latent crossfade frames, waveform crossfade seconds), as upstream."""
    s = max(0.0, min(1.0, strength))
    if mode == "aggressive":
        return 0.0, 0, 0.0
    if mode == "conservative":
        return 1.0, 25, 0.05
    inv = 1.0 - s
    return inv, round(25 * inv), 0.05 * inv


def silence_slice(silence: torch.Tensor, n: int) -> torch.Tensor:
    """`[n, 64]` of the silence latent `[1, L, 64]`, tiled when longer than it."""
    avail = silence.shape[1]
    if n <= avail:
        return silence[0, :n]
    return silence[0].repeat(-(-n // avail), 1)[:n]


def reference_clip(ref: torch.Tensor, seed: int) -> torch.Tensor:
    """30 s of the reference: three 10 s pieces from its front, middle and back (repeated first when shorter), with
    the piece offsets drawn from the seed (upstream draws them at random)."""
    rng = random.Random(seed)
    target, piece = 30 * SAMPLE_RATE, 10 * SAMPLE_RATE
    if ref.shape[-1] < target:
        ref = ref.repeat(1, math.ceil(target / ref.shape[-1]))
    total = ref.shape[-1]
    third = total // 3
    a = rng.randint(0, max(0, third - piece))
    b = third + rng.randint(0, max(0, third - piece))
    c = 2 * third + rng.randint(0, max(0, (total - 2 * third) - piece))
    return torch.cat([ref[:, a:a + piece], ref[:, b:b + piece], ref[:, c:c + piece]], dim=-1)


def prepare(req: Request, *, encode: Callable[[torch.Tensor], torch.Tensor], silence: torch.Tensor,
            hints_from_codes: Callable[[list[int]], torch.Tensor] | None) -> Prepared:
    """Target audio and latents, chunk masks, source latents and the text fields of one request (one item; the
    batch repeats it). `encode`: waveform `[2, S]` -> latents `[T, 64]`."""
    task = req.task
    codes = req.codes or None
    src = req.src
    if task == "text2music":
        src = None
    duration = req.duration
    left = right = 0.0
    repaint: tuple[float, float] | None = None
    if src is not None:
        src_dur = src.shape[-1] / SAMPLE_RATE
        if task in ("repaint", "lego"):
            end = req.repaint_end if req.repaint_end is not None and req.repaint_end >= 0 else src_dur
            left = max(0.0, -req.repaint_start)
            right = max(0.0, end - src_dur)
            src = F.pad(src, (int(left * SAMPLE_RATE), int(right * SAMPLE_RATE)))
            repaint = (req.repaint_start + left, end + left)
        duration = src_dur  # the metas carry the source length, as upstream
        wave = src
    else:
        if task in ("repaint", "lego") and req.repaint_end is not None and req.repaint_end > req.repaint_start:
            repaint = (req.repaint_start, req.repaint_end)
        seconds = max(0.1, round(float(duration or 30.0), 1))
        wave = torch.zeros(2, int(seconds * SAMPLE_RATE))
    hints = None
    if codes is not None and hints_from_codes is not None:
        hints = hints_from_codes(codes)  # [T, 64]
        target = hints
        if src is None:
            wave = torch.zeros(2, max(1, hints.shape[0] * HOP))
    elif src is None or src.abs().sum() <= 1e-6:
        target = silence_slice(silence, wave.shape[-1] // HOP)
    else:
        target = encode(wave)
    length = target.shape[0]
    frames = max(MIN_FRAMES, length)
    tile = silence_slice(silence, frames).to(target)
    if length < frames:
        target = torch.cat([target, silence_slice(silence, frames - length).to(target)], dim=0)
    chunk = torch.ones(frames)
    is_cover = task == "cover" or codes is not None
    rmask = None
    if repaint is not None:
        a = max(0, min(int(repaint[0] * SAMPLE_RATE // HOP), frames - 1))
        b = max(a + 1, min(int(repaint[1] * SAMPLE_RATE // HOP), frames))
        chunk = torch.zeros(frames)
        chunk[a:b] = 1.0
        rmask = chunk.bool()
        is_cover = False
    has_audio = codes is not None or (src is not None and src.abs().sum() > 1e-6)
    if has_audio:
        source = target.clone()
        if repaint is not None and task != "lego":
            a, b = int(rmask.nonzero()[0]), int(rmask.nonzero()[-1]) + 1
            source[a:b] = tile[a:b]
    else:
        source = tile.clone()
    if hints is not None and hints.shape[0] < frames:
        hints = torch.cat([hints, silence_slice(silence, frames - hints.shape[0]).to(hints)], dim=0)
    if hints is not None:
        hints = hints[:frames]
    b = max(1, req.batch)
    metas = T.metas_text(req.bpm, req.keyscale, req.time_signature, duration)
    return Prepared(
        src_latents=source[None].repeat(b, 1, 1), target_latents=target[None].repeat(b, 1, 1), chunk=chunk[None].repeat(b, 1),
        is_cover=torch.tensor([is_cover] * b), repaint_mask=None if rmask is None else rmask[None].repeat(b, 1),
        hints=None if hints is None else hints[None].repeat(b, 1, 1), target_samples=wave.shape[-1],
        src_wave=src if repaint is not None else None, repaint_seconds=repaint, metas=metas, caption=req.caption,
        lyrics=req.lyrics[: T.MAX_LYRIC_CHARS], language=req.language or "unknown",
        instruction=T.instruction(task, req.track, req.complete_tracks))


@dataclass
class Condition:
    text: torch.Tensor  # [B, Lt, 1024]
    text_mask: torch.Tensor
    lyric: torch.Tensor  # [B, Ll, 1024]
    lyric_mask: torch.Tensor
    non_cover_text: torch.Tensor | None = None
    non_cover_mask: torch.Tensor | None = None


def _pad(rows: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(r.shape[0] for r in rows)
    out = rows[0].new_zeros(len(rows), n, rows[0].shape[-1])
    mask = torch.zeros(len(rows), n, dtype=torch.long, device=rows[0].device)
    for i, r in enumerate(rows):
        out[i, : r.shape[0]] = r
        mask[i, : r.shape[0]] = 1
    return out, mask


def encode_text(te, p: Prepared, batch: int, *, cover_strength: float) -> Condition:
    prompt = T.caption_prompt(p.instruction, p.caption, p.metas)
    text = te.encode(prompt)
    lyric = te.embed(T.lyrics_prompt(p.lyrics, p.language))
    t, tm = _pad([text] * batch)
    ly, lm = _pad([lyric] * batch)
    cond = Condition(t, tm, ly, lm)
    if cover_strength < 1.0:
        nt, nm = _pad([te.encode(T.caption_prompt(T.DIT_INSTRUCTION, p.caption, p.metas))] * batch)
        cond.non_cover_text, cond.non_cover_mask = nt, nm
    return cond


# ---------------------------------------------------------------------------------------------------- guidance


class _Momentum:
    def __init__(self, momentum: float = -0.75) -> None:
        self.momentum, self.avg = momentum, 0

    def update(self, v):
        self.avg = v + self.momentum * self.avg


def apg(cond, uncond, scale, momentum: _Momentum | None, eta=0.0, norm_threshold=2.5, dims=(1,)):
    diff = cond - uncond
    if momentum is not None:
        momentum.update(diff)
        diff = momentum.avg
    if norm_threshold > 0:
        diff = diff * torch.minimum(torch.ones_like(diff), norm_threshold / diff.norm(p=2, dim=dims, keepdim=True))
    v0, v1 = diff.double(), F.normalize(cond.double(), dim=dims)
    par = (v0 * v1).sum(dim=dims, keepdim=True) * v1
    orth = (v0 - par).to(cond.dtype)
    return cond + (scale - 1) * (orth + eta * par.to(cond.dtype))


def cfg(cond, uncond, scale):
    return uncond + scale * (cond - uncond)


def adg(x, cond, uncond, sigma: float, scale: float, angle_clip: float = 3.14 / 6):
    n, t, c = cond.shape
    sig = torch.full((n, 1, 1), float(sigma), device=x.device, dtype=x.dtype)
    w = scale - 1
    w = w * (w > 0) + 1e-3
    hat_c, hat_u = x - sig * cond, x - sig * uncond
    diff = hat_c - hat_u
    a, b = hat_c.reshape(-1, c).double(), hat_u.reshape(-1, c).double()
    cos = ((a / a.norm(dim=1, keepdim=True)) * (b / b.norm(dim=1, keepdim=True))).sum(1, keepdim=True).clamp(-1 + 1e-6, 1 - 1e-6)
    theta = torch.acos(cos).view(n, t, 1)
    theta_new = torch.clip(w * theta, -angle_clip, angle_clip)
    d, u = diff.reshape(n * t, c).float(), hat_u.reshape(n * t, c).float()
    proj = ((d * u).sum(1, keepdim=True) / ((u * u).sum(1, keepdim=True) + 1e-8)) * u
    perp = (d - proj).reshape(n, t, c)
    sin = torch.sin(theta)
    new = torch.cos(theta_new) * hat_c + perp * torch.sin(theta_new) / sin * (sin > 1e-3) + perp * w * (sin <= 1e-3)
    return ((x - new) / sig).reshape(n, t, c).to(x.dtype)


def _haar(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """One-level orthonormal Haar DWT along time of `[B, T, C]` (odd T zero-padded, as pytorch_wavelets' zero mode)."""
    n = x.shape[1]
    if n % 2:
        x = F.pad(x, (0, 0, 0, 1))
    a, b = x[:, 0::2], x[:, 1::2]
    return (a + b) / math.sqrt(2), (a - b) / math.sqrt(2), n


def _ihaar(lo: torch.Tensor, hi: torch.Tensor, n: int) -> torch.Tensor:
    a, b = (lo + hi) / math.sqrt(2), (lo - hi) / math.sqrt(2)
    return torch.stack([a, b], dim=2).reshape(lo.shape[0], -1, lo.shape[-1])[:, :n]


def dcw(x: torch.Tensor, denoised: torch.Tensor, t: float, low: float = 0.05, high: float = 0.02) -> torch.Tensor:
    """Differential correction in the wavelet domain, "double" mode with the Haar basis (upstream's turbo default):
    the low band pushed away from the denoised estimate by t*low, the high band by (1-t)*high."""
    xl, xh, n = _haar(x.float())
    yl, yh, _ = _haar(denoised.float())
    ls, hs = t * low, (1.0 - t) * high
    if ls:
        xl = xl + ls * (xl - yl)
    if hs:
        xh = xh + hs * (xh - yh)
    return _ihaar(xl, xh, n).to(x.dtype)


# ---------------------------------------------------------------------------------------------------- sampling


def schedule(turbo: bool, steps: int, shift: float) -> list[float]:
    """Flow times from 1 down (the final 0 left out for turbo; included for base), with the shift
    t' = s t / (1 + (s - 1) t). Turbo is capped at 20 steps, as upstream."""
    if turbo:
        n = max(1, min(int(steps), 20))
        raw = [1.0 - i / n for i in range(n)]
    else:
        raw = [1.0 - i / max(1, int(steps)) for i in range(int(steps) + 1)]
    return [shift * t / (1.0 + (shift - 1.0) * t) for t in raw] if shift != 1.0 else raw


def prepare_condition(model, cond_text, cond_mask, lyric, lyric_mask, refer, refer_order, src, chunk, is_cover, silence, hints):
    enc, enc_mask = model.encoder(cond_text, cond_mask, lyric, lyric_mask, refer, refer_order)
    if hints is not None:
        lm = hints[:, : src.shape[1]]
    elif bool(is_cover.any()):
        q, _ = model.tokenize(src, silence)
        lm = model.detokenizer(q)[:, : src.shape[1]]
    else:
        lm = src
    src = torch.where(is_cover.view(-1, 1, 1).to(src.device), lm.to(src), src)
    chunk64 = chunk.unsqueeze(-1).repeat(1, 1, src.shape[-1]).to(src)
    return enc, enc_mask, torch.cat([src, chunk64], dim=-1)


@torch.no_grad()
def sample(model, cond: Condition, p: Prepared, refer: torch.Tensor, refer_order: torch.Tensor, silence: torch.Tensor,
           req: Request, *, turbo: bool, noise: torch.Tensor, check=None, progress=None) -> torch.Tensor:
    """The flow sampler of the turbo and base `generate_audio` (ode / sde, euler / heun), with the cover switch,
    repaint injection and boundary blend and DCW. `noise` `[B, T, 64]`."""
    dt = model.null_condition_emb.dtype
    dev = model.null_condition_emb.device
    to = dict(device=dev, dtype=dt)
    src, chunk = p.src_latents.to(**to), p.chunk.to(**to)
    sil = silence.to(**to)
    hints = None if p.hints is None else p.hints.to(**to)
    cover = p.is_cover.to(dev)
    enc, enc_mask, ctx = prepare_condition(model, cond.text.to(**to), cond.text_mask.to(dev), cond.lyric.to(**to),
                                           cond.lyric_mask.to(dev), refer.to(**to), refer_order.to(dev), src, chunk, cover, sil, hints)
    alt = None
    if req.cover_strength < 1.0 and cond.non_cover_text is not None:
        sil_src = silence_slice(sil, src.shape[1])[None].repeat(src.shape[0], 1, 1)
        alt = prepare_condition(model, cond.non_cover_text.to(**to), cond.non_cover_mask.to(dev), cond.lyric.to(**to),
                                cond.lyric_mask.to(dev), refer.to(**to), refer_order.to(dev), sil_src, chunk,
                                torch.zeros_like(cover), sil, None)
    times = schedule(turbo, req.steps, req.shift)
    use_cfg = not turbo and req.guidance > 1.0
    noise = noise.to(**to)
    if req.cover_noise > 0.0:
        level = 1.0 - req.cover_noise
        pool = times if turbo else times[:-1]
        nearest = min(pool, key=lambda v: abs(v - level))
        start = pool.index(nearest)
        x = nearest * noise + (1 - nearest) * src
        times = times[start:]
    else:
        x = noise
    steps = len(times) if turbo else len(times) - 1
    cover_steps = int(steps * req.cover_strength)
    inject_ratio, cf_frames, _ = repaint_config(req.repaint_mode, req.repaint_strength)
    rmask = None if p.repaint_mask is None else p.repaint_mask.to(dev)
    clean = p.target_latents.to(**to) if rmask is not None else None
    use_dcw = turbo if req.dcw is None else req.dcw
    use_heun = req.sampler == "heun" and req.method == "ode"
    momentum = _Momentum()
    bsz = x.shape[0]

    def conds(e, m, c):
        if use_cfg:
            return (torch.cat([e, model.null_condition_emb.expand_as(e)]), torch.cat([m, m]), torch.cat([c, c]))
        return e, m, c

    e, m, c = conds(enc, enc_mask, ctx)
    kv = model.decoder.cross_kv(e)

    def velocity(xt, t: float) -> torch.Tensor:
        xin = torch.cat([xt, xt]) if use_cfg else xt
        tt = torch.full((xin.shape[0],), t, device=dev, dtype=dt)
        v = model.decoder(xin, tt, c, kv)
        if not use_cfg:
            return v
        vc, vu = v.chunk(2)
        if not (req.cfg_start <= t <= req.cfg_end):
            return vc
        if req.guidance_mode == "adg":
            return adg(xt, vc, vu, t, req.guidance) if t > 0 else cfg(vc, vu, req.guidance)
        if req.guidance_mode == "cfg":
            return cfg(vc, vu, req.guidance)
        return apg(vc, vu, req.guidance, momentum)

    switched = False
    for i in range(steps):
        if i >= cover_steps and not switched and alt is not None:
            switched = True
            e, m, c = conds(*alt)
            kv = model.decoder.cross_kv(e)
        t = float(times[i])
        v = velocity(x, t)
        before, v_raw = x, v  # DCW's denoised estimate uses the single-evaluation velocity
        last = turbo and i == steps - 1
        if last:
            x = x - v * t
        elif req.method == "sde":
            t_next = float(times[i + 1]) if turbo else 1.0 - (i + 1) / steps
            x = t_next * torch.randn(x.shape, generator=_gen(req.seed + 7919 * (i + 1), dev), device=dev, dtype=dt) + (1 - t_next) * (x - v * t)
        else:
            t_next = float(times[i + 1])
            if use_heun:
                xp = x - v * (t - t_next)
                if use_cfg and req.guidance_mode == "apg":  # upstream's corrector uses plain CFG for APG
                    xin = torch.cat([xp, xp])
                    vv = model.decoder(xin, torch.full((xin.shape[0],), t_next, device=dev, dtype=dt), c, kv)
                    vc2, vu2 = vv.chunk(2)
                    v2 = cfg(vc2, vu2, req.guidance) if req.cfg_start <= t_next <= req.cfg_end else vc2
                else:
                    v2 = velocity(xp, t_next)
                v = 0.5 * (v + v2)
            x = x - v * (t - t_next)
        if use_dcw:
            x = dcw(x, before - v_raw * t, t)
        if last:
            break
        t_after = float(times[i + 1]) if (turbo or req.method != "sde") else 1.0 - (i + 1) / steps
        if rmask is not None and i < round(inject_ratio * steps):
            z = t_after * noise + (1.0 - t_after) * clean
            x = torch.where(rmask.unsqueeze(-1).expand_as(x), x, z)
        if check is not None:
            check()
        if progress is not None:
            progress(i + 1, steps)
    if rmask is not None and cf_frames > 0:
        x = _boundary_blend(x, clean, rmask, cf_frames)
    return x


def _gen(seed: int, dev) -> torch.Generator:
    return torch.Generator(device=dev).manual_seed(int(seed) & 0xFFFFFFFFFFFF)


def _boundary_blend(x, clean, mask, cf):
    soft = mask.float().clone()
    for b in range(mask.shape[0]):
        row = mask[b]
        if row.all() or not row.any():
            continue
        idx = torch.nonzero(row).squeeze(-1)
        left, right = int(idx[0]), int(idx[-1]) + 1
        fs = max(left - cf, 0)
        if left - fs > 0:
            soft[b, fs:left] = torch.linspace(0, 1, left - fs + 2, device=soft.device)[1:-1]
        fe = min(right + cf, mask.shape[1])
        if fe - right > 0:
            soft[b, right:fe] = torch.linspace(1, 0, fe - right + 2, device=soft.device)[1:-1]
    w = soft.unsqueeze(-1).to(x)
    return w * x + (1 - w) * clean


def splice(wave: torch.Tensor, src: torch.Tensor, seconds: tuple[float, float], crossfade: float) -> torch.Tensor:
    """After decoding a repaint: the source waveform outside the region, the decode inside, short ramps at the edges."""
    n = min(wave.shape[-1], src.shape[-1])
    a = max(0, min(int(seconds[0] * SAMPLE_RATE), n))
    b = max(a, min(int(seconds[1] * SAMPLE_RATE), n))
    if a == 0 and b >= n:
        return wave
    m = torch.zeros(n)
    m[a:b] = 1.0
    cs = int(crossfade * SAMPLE_RATE)
    if cs > 0:
        fs = max(a - cs, 0)
        if a - fs > 0:
            m[fs:a] = torch.linspace(0, 1, a - fs + 2)[1:-1]
        fe = min(b + cs, n)
        if fe - b > 0:
            m[b:fe] = torch.linspace(1, 0, fe - b + 2)[1:-1]
    m = m.to(wave)
    out = wave.clone()
    out[..., :n] = m * wave[..., :n] + (1 - m) * src[..., :n].to(wave)
    return out
