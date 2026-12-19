"""Tensor operations behind the edit nodes. Frames are [F, H, W, C] (uint8, fp16 or float32 0..1), audio is [B, C, S]."""

from __future__ import annotations

import math

import graft as g
import torch
import torch.nn.functional as F

EPS = 1e-6


def require_frames(video: g.VideoValue, name: str = "video") -> torch.Tensor:
    if video.frames is None:
        raise g.UserError(f"{name} is not loaded into memory; load its frames first")
    f = video.frames
    if f.ndim != 4 or f.shape[0] < 1:
        raise g.UserError(f"{name} has no frames")
    return f


def cpu_frames(video: g.VideoValue, name: str = "video") -> torch.Tensor:
    """The frames in RAM, where the edits that combine clips run: a clip fresh from a VAE is still on the card, a loaded one
    is not."""
    return require_frames(video, name).cpu()


def to_float(frames: torch.Tensor) -> torch.Tensor:
    return frames.float() / 255.0 if frames.dtype == torch.uint8 else frames.float()


def from_float(x: torch.Tensor, like: torch.dtype) -> torch.Tensor:
    x = x.clamp(0, 1)
    if like == torch.uint8:
        return (x * 255.0 + 0.5).to(torch.uint8)
    return x.to(like)


def common_dtype(*tensors: torch.Tensor) -> torch.dtype:
    dts = {t.dtype for t in tensors}
    return dts.pop() if len(dts) == 1 else torch.float32


def with_frames(video: g.VideoValue, frames: torch.Tensor, audio="keep", fps: float | None = None) -> g.VideoValue:
    """`video` with other frames: its rate (the exact one too) and its sound stay, unless given."""
    return g.VideoValue(frames=frames, fps=float(fps if fps else video.fps), audio=video.audio if audio == "keep" else audio,
                        fps_num=None if fps else video.fps_num, fps_den=None if fps else video.fps_den)


# ---- audio ----

def audio_len_s(audio: g.AudioValue) -> float:
    return audio.waveform.shape[-1] / audio.sample_rate


def slice_audio(audio: g.AudioValue | None, t0: float, t1: float) -> g.AudioValue | None:
    if audio is None:
        return None
    s = audio.waveform.shape[-1]
    a = max(0, min(s, int(round(t0 * audio.sample_rate))))
    b = max(a, min(s, int(round(t1 * audio.sample_rate))))
    return g.AudioValue(waveform=audio.waveform[..., a:b].contiguous(), sample_rate=audio.sample_rate, labels=audio.labels)


def stretch_audio(audio: g.AudioValue | None, samples: int) -> g.AudioValue | None:
    """Linear resample to `samples` long (speed changes pitch with it)."""
    if audio is None:
        return None
    w = audio.waveform
    if w.shape[-1] == samples or samples < 1:
        return audio
    flat = w.reshape(-1, 1, w.shape[-1]).float()
    out = F.interpolate(flat, size=samples, mode="linear", align_corners=False).reshape(*w.shape[:-1], samples)
    return g.AudioValue(waveform=out, sample_rate=audio.sample_rate, labels=audio.labels)


def reverse_audio(audio: g.AudioValue | None) -> g.AudioValue | None:
    if audio is None:
        return None
    return g.AudioValue(waveform=audio.waveform.flip(-1).contiguous(), sample_rate=audio.sample_rate, labels=audio.labels)


def _match_audio(a: g.AudioValue, rate: int, channels: int) -> torch.Tensor:
    w = a.waveform.float().cpu()
    if a.sample_rate != rate:
        n = max(1, int(round(w.shape[-1] * rate / a.sample_rate)))
        w = F.interpolate(w.reshape(-1, 1, w.shape[-1]), size=n, mode="linear", align_corners=False).reshape(*w.shape[:-1], n)
    if w.shape[1] != channels:
        w = w.mean(1, keepdim=True).expand(-1, channels, -1) if channels > 1 or w.shape[1] > 1 else w
    return w


def join_audio(parts: list[tuple[g.AudioValue | None, float]], overlaps: list[float]) -> g.AudioValue | None:
    """Join the audio of clips (each with its length in seconds; a clip without audio is silence). `overlaps[i]` seconds of
    clip i+1 cross-fade with the end of clip i. None when no clip has audio."""
    have = [a for a, _ in parts if a is not None]
    if not have:
        return None
    rate = have[0].sample_rate
    ch = max(a.waveform.shape[1] for a in have)
    batch = have[0].waveform.shape[0]
    out: torch.Tensor | None = None
    for i, (a, dur) in enumerate(parts):
        if a is None:
            w = torch.zeros(batch, ch, int(round(dur * rate)))
        else:
            w = _match_audio(a, rate, ch)
            if w.shape[0] != batch:
                w = w[:1].expand(batch, -1, -1)
        if out is None:
            out = w
            continue
        n = min(int(round(overlaps[i - 1] * rate)), out.shape[-1], w.shape[-1])
        if n > 0:
            ramp = torch.linspace(0, 1, n + 2)[1:-1]
            mix = out[..., -n:] * (1 - ramp) + w[..., :n] * ramp
            out = torch.cat([out[..., :-n], mix, w[..., n:]], -1)
        else:
            out = torch.cat([out, w], -1)
    same = all(a.labels == have[0].labels for a in have) and have[0].waveform.shape[1] == ch
    return g.AudioValue(waveform=out, sample_rate=rate, labels=have[0].labels if same else None)


# ---- trim ----

def trim_range(count: int, fps: float, start: float, end: float, unit: str) -> tuple[int, int]:
    """[a, b) frame range; `end` 0 = to the end. In seconds the range is rounded to the nearest frame."""
    if unit == "seconds":
        a, b = int(round(start * fps)), (count if end <= 0 else int(round(end * fps)))
    else:
        a, b = int(start), (count if end <= 0 else int(end))
    a, b = max(0, a), min(count, b)
    if b <= a:
        raise g.UserError(f"the trim keeps no frames (start {start:g}, end {end:g}, the video has {count} frames, {count / fps:.2f} s)")
    return a, b


def trim(video: g.VideoValue, start: float, end: float, unit: str) -> g.VideoValue:
    f = require_frames(video)
    a, b = trim_range(int(f.shape[0]), float(video.fps), start, end, unit)
    return with_frames(video, f[a:b].contiguous(), slice_audio(video.audio, a / video.fps, b / video.fps))


# ---- resize / fit ----

def resize_frames(frames: torch.Tensor, h: int, w: int, fit: str) -> torch.Tensor:
    """Fit frames to h x w: stretch, contain (letterbox in black) or cover (crop the overflow)."""
    H, W = frames.shape[1], frames.shape[2]
    if (H, W) == (h, w):
        return frames
    like = frames.dtype
    out = []
    for i in range(0, frames.shape[0], 16):
        x = to_float(frames[i:i + 16]).permute(0, 3, 1, 2)
        if fit == "stretch":
            y = F.interpolate(x, size=(h, w), mode="bilinear", antialias=True, align_corners=False)
        else:
            s = min(h / H, w / W) if fit == "contain" else max(h / H, w / W)
            nh, nw = max(1, round(H * s)), max(1, round(W * s))
            y = F.interpolate(x, size=(nh, nw), mode="bilinear", antialias=True, align_corners=False)
            if fit == "contain":
                canvas = torch.zeros(y.shape[0], y.shape[1], h, w)
                t, l = (h - nh) // 2, (w - nw) // 2
                canvas[:, :, t:t + nh, l:l + nw] = y
                y = canvas
            else:
                t, l = (nh - h) // 2, (nw - w) // 2
                y = y[:, :, t:t + h, l:l + w]
        out.append(from_float(y.permute(0, 2, 3, 1), like))
    return torch.cat(out)


def retime_frames(frames: torch.Tensor, src_fps: float, dst_fps: float) -> torch.Tensor:
    """Nearest-frame resample to another frame rate (same duration)."""
    if abs(src_fps - dst_fps) < 1e-3:
        return frames
    n = max(1, int(round(frames.shape[0] * dst_fps / src_fps)))
    idx = (torch.arange(n) * src_fps / dst_fps).floor().long().clamp(max=frames.shape[0] - 1)
    return frames[idx]


# ---- concat ----

def concat(videos: list[g.VideoValue], crossfade: int, fit: str) -> g.VideoValue:
    """Join clips at the first clip's size and rate. `crossfade` frames of each join are a linear dissolve (clipped
    to half of the shorter neighbour so a clip never vanishes)."""
    base = videos[0]
    bf = require_frames(base, "video 1")  # shape only
    h, w, c = bf.shape[1], bf.shape[2], min(3, bf.shape[3])
    fps = float(base.fps)
    clips = []
    for i, v in enumerate(videos):
        f = cpu_frames(v, f"video {i + 1}")[..., :c]
        f = retime_frames(f, float(v.fps), fps)
        clips.append(resize_frames(f, h, w, fit))
    dtype = common_dtype(*clips)
    clips = [x if x.dtype == dtype else from_float(to_float(x), dtype) for x in clips]
    overlaps: list[int] = []
    for i in range(len(clips) - 1):
        n = max(0, min(int(crossfade), clips[i].shape[0] // 2, clips[i + 1].shape[0] // 2))
        overlaps.append(n)
    out = clips[0]
    for i in range(1, len(clips)):
        n, nxt = overlaps[i - 1], clips[i]
        if n:
            ramp = torch.linspace(0, 1, n + 2)[1:-1].view(n, 1, 1, 1)
            mix = from_float(to_float(out[-n:]) * (1 - ramp) + to_float(nxt[:n]) * ramp, dtype)
            out = torch.cat([out[:-n], mix, nxt[n:]])
        else:
            out = torch.cat([out, nxt])
    durs = [clips[i].shape[0] / fps for i in range(len(clips))]
    audio = join_audio([(v.audio, durs[i]) for i, v in enumerate(videos)], [o / fps for o in overlaps])
    return with_frames(base, out, audio)


# ---- speed ----

def change_speed(video: g.VideoValue, factor: float, smooth: bool, audio: str) -> g.VideoValue:
    f = cpu_frames(video)
    n = int(f.shape[0])
    if factor <= 0:
        raise g.UserError("speed must be above 0")
    m = max(1, int(round(n / factor)))
    pos = torch.arange(m, dtype=torch.float64) * factor
    pos = pos.clamp(max=n - 1)
    i0 = pos.floor().long()
    if smooth and factor < 1.0 - EPS:
        i1 = (i0 + 1).clamp(max=n - 1)
        wgt = (pos - i0).float().view(-1, 1, 1, 1)
        out = torch.empty((m, *f.shape[1:]), dtype=f.dtype)
        for s in range(0, m, 16):
            sl = slice(s, s + 16)
            out[sl] = from_float(to_float(f[i0[sl]]) * (1 - wgt[sl]) + to_float(f[i1[sl]]) * wgt[sl], f.dtype)
    else:
        out = f[i0]
    if audio == "drop":
        a = None
    else:
        a = stretch_audio(video.audio, int(round(video.audio.waveform.shape[-1] / factor))) if video.audio is not None else None
    return with_frames(video, out, a)


# ---- crop / pad ----

def parse_color(text: str) -> tuple[float, float, float]:
    t = str(text).strip().lstrip("#")
    if len(t) == 3:
        t = "".join(ch * 2 for ch in t)
    try:
        if len(t) != 6:
            raise ValueError
        return tuple(int(t[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError:
        raise g.UserError(f"colour {text!r} is not a hex colour like #202020") from None


def crop_pad(video: g.VideoValue, crop: tuple[int, int, int, int], pad: tuple[int, int, int, int], color: str) -> g.VideoValue:
    """crop and pad are (left, top, right, bottom) in pixels; crop is applied first."""
    f = require_frames(video)
    cl, ct, cr, cb = crop
    H, W = f.shape[1], f.shape[2]
    if cl + cr >= W or ct + cb >= H:
        raise g.UserError(f"the crop ({cl}+{cr} wide, {ct}+{cb} high) leaves nothing of the {W}x{H} frame")
    f = f[:, ct:H - cb, cl:W - cr]
    pl, pt, pr, pb = pad
    if pl or pt or pr or pb:
        h, w, c = f.shape[1] + pt + pb, f.shape[2] + pl + pr, f.shape[3]
        rgb = parse_color(color)
        fill = torch.tensor(rgb[:c] + ((0.0,) * max(0, c - 3)), dtype=torch.float32)
        if f.dtype == torch.uint8:
            fill = (fill * 255).round().to(torch.uint8)
        else:
            fill = fill.to(f.dtype)
        canvas = fill.view(1, 1, 1, c).expand(f.shape[0], h, w, c).clone()
        canvas[:, pt:pt + f.shape[1], pl:pl + f.shape[2]] = f
        f = canvas
    return with_frames(video, f.contiguous())


# ---- reverse ----

def reverse(video: g.VideoValue) -> g.VideoValue:
    f = require_frames(video)
    return with_frames(video, f.flip(0).contiguous(), reverse_audio(video.audio))


# ---- overlay ----

def blend_pixels(base: torch.Tensor, top: torch.Tensor, alpha: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "add":
        mixed = base + top
    elif mode == "multiply":
        mixed = base * top
    elif mode == "screen":
        mixed = 1 - (1 - base) * (1 - top)
    else:
        mixed = top
    return base * (1 - alpha) + mixed * alpha


def overlay(base: g.VideoValue, top: torch.Tensor, mask: torch.Tensor | None, *, x: int, y: int, scale: float, opacity: float,
            start: int, loop: bool, mode: str) -> g.VideoValue:
    """Composite `top` [T, h, w, 3] (and `mask` [T, h, w], 1 = opaque) onto the base frames from frame `start`."""
    bf = cpu_frames(base, "base video")
    n, H, W, _ = bf.shape
    if scale <= 0:
        raise g.UserError("overlay scale must be above 0")
    t = to_float(top[..., :3].cpu())
    m = None if mask is None else mask.float().cpu()
    if abs(scale - 1.0) > 1e-4:
        nh, nw = max(1, round(t.shape[1] * scale)), max(1, round(t.shape[2] * scale))
        t = F.interpolate(t.permute(0, 3, 1, 2), size=(nh, nw), mode="bilinear", antialias=True, align_corners=False).permute(0, 2, 3, 1)
        if m is not None:
            m = F.interpolate(m.unsqueeze(1), size=(nh, nw), mode="bilinear", antialias=True, align_corners=False).squeeze(1)
    oh, ow = t.shape[1], t.shape[2]
    # visible window of the overlay on the base
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + ow), min(H, y + oh)
    if x1 <= x0 or y1 <= y0 or start >= n:
        return with_frames(base, bf)
    sx, sy = x0 - x, y0 - y
    t = t[:, sy:sy + (y1 - y0), sx:sx + (x1 - x0)]
    if m is not None:
        m = m[:, sy:sy + (y1 - y0), sx:sx + (x1 - x0)]
    T = t.shape[0]
    out = bf.clone()
    stop = n if loop or T == 1 else min(n, start + T)
    for s in range(max(0, start), stop, 16):
        e = min(stop, s + 16)
        idx = torch.arange(s, e) - start
        idx = idx % T if loop else idx.clamp(max=T - 1)
        region = to_float(out[s:e, y0:y1, x0:x1, :3])
        alpha = torch.full((e - s, y1 - y0, x1 - x0, 1), float(opacity))
        if m is not None:
            alpha = alpha * m[idx % m.shape[0]].unsqueeze(-1)
        res = blend_pixels(region, t[idx], alpha, mode)
        out[s:e, y0:y1, x0:x1, :3] = from_float(res, out.dtype)
    return with_frames(base, out)


# ---- scenes ----

def scene_boundaries(frames: torch.Tensor, threshold: float, min_frames: int) -> list[int]:
    """First frame of each scene after the first: the mean absolute difference of 64x64 thumbnails between neighbours
    exceeds `threshold` and the scene before it has at least `min_frames` frames."""
    n = int(frames.shape[0])
    prev, cuts, last = None, [], 0
    for s in range(0, n, 32):
        x = to_float(frames[s:s + 32, :, :, :3]).permute(0, 3, 1, 2)
        th = F.adaptive_avg_pool2d(x, 64)
        seq = th if prev is None else torch.cat([prev, th])
        d = (seq[1:] - seq[:-1]).abs().mean((1, 2, 3))
        off = s if prev is None else s - 1  # d[k] compares frame (off + k) with (off + k + 1)
        for k, v in enumerate(d.tolist()):
            i = off + k + 1
            if v > threshold and i - last >= min_frames:
                cuts.append(i)
                last = i
        prev = th[-1:]
    return cuts


def split_at(video: g.VideoValue, cuts: list[int]) -> list[g.VideoValue]:
    f = require_frames(video)
    edges = [0, *cuts, int(f.shape[0])]
    fps = float(video.fps)
    return [with_frames(video, f[a:b].contiguous(), slice_audio(video.audio, a / fps, b / fps)) for a, b in zip(edges[:-1], edges[1:])]
