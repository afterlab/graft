"""One MMAudio generation: video frames and text in, audio out.

Follows the reference sampler (Euler flow matching with classifier-free guidance) and its frame preparation: CLIP sees 8 frames
per second squashed to 384 px, the Synchformer sees 25 frames per second with the short side at 224 and a centre crop.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import torch
import torch.nn.functional as F

from graft_mmaudio.net.sequence_config import SequenceConfig

CLIP_SIZE = 384
SYNC_SIZE = 224
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
MAX_DURATION = 8.0  # the length the models were trained on
MIN_DURATION = 1.0


def sequence(base: SequenceConfig, duration: float) -> SequenceConfig:
    return dataclasses.replace(base, duration=float(duration))


def pick_indices(n: int, fps: float, rate: float, count: int) -> list[int]:
    """For each of `count` output times at `rate` per second, the first of `n` source frames (frame j at j / fps s) at or after it,
    as the reference reads a video file (mmaudio/data/av_utils.py read_frames); past the clip's last frame, the last frame.
    The output times are summed in steps of 1 / rate in float64 as the reference does, so where a sum lands just past a frame's
    time (at 1 s, 2 s, ... of a 24 fps clip read at 25 per second) the next frame is taken, as there."""
    last, idx, t, j = n - 1, [], 0.0, 0
    step = 1.0 / rate
    for _ in range(count):
        while j < last and j / fps < t:
            j += 1
        idx.append(j)
        t += step
    return idx


def pick_frames(frames: torch.Tensor, fps: float, rate: float, count: int) -> torch.Tensor:
    """`count` frames at `rate` per second from a clip at `fps` (`pick_indices`)."""
    return frames[pick_indices(frames.shape[0], fps, rate, count)]


def _resize(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bicubic with antialias on 8-bit frames, as the reference resizes the uint8 frames it reads (torchvision's Resize on a uint8
    tensor; torch's uint8 kernel runs on the CPU): the same frames give the same pixels. Float frames are rounded to 8 bits first."""
    u = (x.detach().to("cpu", torch.float32).clamp(0.0, 1.0) * 255.0).round_().to(torch.uint8).contiguous(memory_format=torch.channels_last)
    y = F.interpolate(u, size=size, mode="bicubic", align_corners=False, antialias=True)
    return (y.float() / 255.0).contiguous().to(x.device)


def clip_input(frames: torch.Tensor, fps: float, seq: SequenceConfig) -> torch.Tensor:
    """[T, 3, 384, 384] CLIP-normalised frames: `seq.clip_seq_len` frames at 8 fps, each squashed (not cropped) to 384 x 384."""
    x = pick_frames(frames, fps, seq.clip_frame_rate, seq.clip_seq_len).permute(0, 3, 1, 2).float()
    x = _resize(x, (CLIP_SIZE, CLIP_SIZE))
    mean = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def sync_size(h: int, w: int) -> tuple[int, int]:
    """The short side to 224 and the long side to int(224 * long / short), as torchvision's Resize(224) the reference uses."""
    if h <= w:
        return SYNC_SIZE, int(SYNC_SIZE * w / h)
    return int(SYNC_SIZE * h / w), SYNC_SIZE


def sync_crop(h: int, w: int) -> tuple[int, int]:
    """Top and left of the 224 x 224 centre crop, rounded as torchvision's CenterCrop (round half to even: 640 x 352 resized
    to 407 x 224 is cropped from column 92, not 91)."""
    return int(round((h - SYNC_SIZE) / 2.0)), int(round((w - SYNC_SIZE) / 2.0))


def sync_input(frames: torch.Tensor, fps: float, seq: SequenceConfig) -> torch.Tensor:
    """[T, 3, 224, 224] frames in -1..1: `duration * 25` frames at 25 fps, short side to 224, centre crop."""
    count = int(seq.duration * seq.sync_frame_rate)
    x = pick_frames(frames, fps, seq.sync_frame_rate, count).permute(0, 3, 1, 2).float()
    x = _resize(x, sync_size(*x.shape[-2:]))
    top, left = sync_crop(*x.shape[-2:])
    x = x[..., top : top + SYNC_SIZE, left : left + SYNC_SIZE]
    return (x - 0.5) / 0.5


@torch.no_grad()
def encode_clip(clip, x: torch.Tensor, batch: int = 40) -> torch.Tensor:
    """[1, T, 1024] normalised image embeddings."""
    out = [clip.encode_image(x[i : i + batch], normalize=True) for i in range(0, x.shape[0], batch)]
    return torch.cat(out).unsqueeze(0)


@torch.no_grad()
def encode_sync(sync, x: torch.Tensor, seq: SequenceConfig, batch: int = 8) -> torch.Tensor:
    """[1, segments * 8, 768] Synchformer features: overlapping 16-frame segments with a step of 8."""
    t = x.shape[0]
    n = (t - seq.sync_num_frames_per_segment) // seq.sync_step_size + 1
    seg = torch.stack([x[i * seq.sync_step_size : i * seq.sync_step_size + seq.sync_num_frames_per_segment] for i in range(n)])
    seg = seg.unsqueeze(1)  # [segments, 1, 16, 3, H, W]
    out = torch.cat([sync(seg[i : i + batch]) for i in range(0, n, batch)])  # [segments, 1, 8, D]
    return out.reshape(1, n * out.shape[2], out.shape[-1])


@torch.no_grad()
def encode_text(clip, tokenizer, text: str) -> torch.Tensor:
    """[1, 77, 1024]: the normalised sequence after the final layer norm."""
    return clip.encode_text(tokenizer(text).to(next(clip.parameters()).device), normalize=True)


@torch.no_grad()
def sample(net, cond, empty, *, seed: int, steps: int, cfg: float, dtype: torch.dtype, device: torch.device,
           cancel: Callable[[], None] | None = None, progress: Callable[[int, int], None] | None = None) -> torch.Tensor:
    """Euler flow matching from noise (t = 0) to data (t = 1); returns the un-normalised latent [1, N, C] in float32."""
    gen = torch.Generator("cpu").manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    x = torch.randn((1, net.latent_seq_len, net.latent_dim), generator=gen).to(device)
    ts = torch.linspace(0.0, 1.0, steps + 1)
    for i in range(steps):
        if cancel is not None:
            cancel()
        t = ts[i].to(device=device, dtype=dtype)
        flow = net.ode_wrapper(t, x.to(dtype), cond, empty, cfg)
        x = x + (ts[i + 1] - ts[i]).item() * flow.float()
        if progress is not None:
            progress(i + 1, steps)
    return x * net.latent_std.float() + net.latent_mean.float()


@torch.no_grad()
def decode(vae, vocoder, latent: torch.Tensor, samples: int) -> torch.Tensor:
    """[1, samples] mono waveform in -1..1 from the latent: audio VAE to a mel spectrogram, then the vocoder."""
    mel = vae.decode(latent.transpose(1, 2).to(next(vae.parameters()).dtype))
    wave = vocoder(mel.to(next(vocoder.parameters()).dtype)).float()
    return wave.reshape(1, -1)[:, :samples].clamp(-1.0, 1.0)
