"""Loxi-Edit's streaming loop (Soul-AILab/Loxi-Edit `eval_loxi_edit.py`, Apache-2.0).

Chunk 0 denoises two latent frames, every later chunk one; each chunk takes four steps at t = 1000, 937.5, 833.33 and 625 (the high
noise expert while t >= 834, the low noise one below) with the x0 re-noising update: x0 = x - t / 1000 * flow, then the next step's
latent is (1 - t' / 1000) x0 + t' / 1000 * new noise (t' = 0 after the last step, which leaves x0). The driving video is encoded and
the result decoded per chunk with the Wan 2.1 VAE's causal caches: driving latent 0 is frame 0, latent k frames 1 + 4 (k - 1) to 4 k.

Pictures are fitted as the release fits them (`center_rescale_crop_keep_ratio`, PIL bicubic): the driving frames scaled to cover
the size and cropped in the middle, the reference picture scaled to fit inside it and padded with white.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from PIL import Image

from graft_core.components.vae.wan import FeatCache, WanVAE, _norm
from graft_core.families.wan.loxi.cache import StepCache, copy_back
from graft_core.families.wan.loxi.network import LoxiModel, angles, call_freqs, frame_len

TIMESTEPS = (1000.0, 937.5, 833.3333, 625.0, 0.0)  # the release's, as float32 tensors
SWITCH = 834.0  # the high-noise expert at t >= SWITCH
LATENT = 16
STEPS = len(TIMESTEPS) - 1


def chunk_count(frames: int) -> int:
    """Chunks a driving clip of `frames` frames gives: one per driving latent after the first (`1 + (frames - 1) // 4` latents)."""
    return max(0, (frames - 1) // 4)


def output_frames(chunks: int) -> int:
    return 1 + 4 * chunks if chunks else 0


def driving_span(latent: int) -> tuple[int, int]:
    """The driving frames of driving latent `latent`."""
    return (0, 1) if latent == 0 else (1 + 4 * (latent - 1), 1 + 4 * latent)


def fit(picture: np.ndarray, height: int, width: int, mode: str) -> torch.Tensor:
    """An RGB uint8 picture `[H, W, 3]` fitted to `height` x `width` as the release does: `crop` scales it to cover the size and cuts
    the middle, `pad` scales it to fit inside and pads with white; PIL bicubic. Returns `[3, height, width]` float32 in -1..1."""
    image = Image.fromarray(picture)
    w, h = image.size
    scale = max(width / w, height / h) if mode == "crop" else min(width / w, height / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    image = image.resize((nw, nh), resample=Image.BICUBIC)
    if mode == "crop":
        left, top = (nw - width) // 2, (nh - height) // 2
        image = image.crop((left, top, left + width, top + height))
    else:
        canvas = Image.new("RGB", (width, height), (255, 255, 255))
        canvas.paste(image, ((width - nw) // 2, (height - nh) // 2))
        image = canvas
    pixels = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1).float().div_(255.0)
    return pixels * 2.0 - 1.0


def to_uint8(frames: torch.Tensor) -> np.ndarray:
    """Float frames `[..., 3]` in 0..1 -> uint8, rounded (the frames of a decoded file are exact multiples of 1 / 255)."""
    return frames.clamp(0, 1).mul(255.0).round().to(torch.uint8).numpy()


class Codec:
    """The Wan 2.1 VAE one chunk at a time, with one causal cache for the driving clip and one for the result."""

    def __init__(self, vae: WanVAE, device: torch.device):
        self.vae, self.device = vae, device
        self.dtype = next(vae.decoder.parameters()).dtype
        self.mean, self.std = _norm(vae, device)
        self.enc, self.dec = FeatCache(), FeatCache()
        self.decoded = 0

    def encode(self, pixels: torch.Tensor, cache: FeatCache | None) -> torch.Tensor:
        """`[3, F, H, W]` in -1..1 -> the model-space latent `[16, f, h, w]` float32."""
        if cache is not None:
            cache.start()
        z = self.vae.encode_chunk(pixels[None].to(self.device, self.dtype), cache).float()
        return ((z - self.mean) / self.std)[0]

    def reference(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.encode(pixels[:, None], None)

    def driving(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.encode(pixels, self.enc)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """A chunk's latent `[16, f, h, w]` -> its frames `[F, H, W, 3]` in 0..1 on the CPU, one latent frame at a time."""
        z = (latent[None].float() * self.std + self.mean).to(self.dtype)
        out = []
        for j in range(z.shape[2]):
            self.dec.start()
            out.append(self.vae.decode_chunk(z[:, :, j:j + 1], self.dec, first=self.decoded == 0)[0])
            self.decoded += 1
        frames = torch.cat(out, dim=1).float().add_(1.0).div_(2.0)
        return frames.permute(1, 2, 3, 0).cpu()


class Stream:
    """The denoising of one clip, chunk by chunk (`chunk`), with its four step caches."""

    def __init__(self, high: LoxiModel, low: LoxiModel, context: torch.Tensor, reference: torch.Tensor, height: int, width: int, *,
                 device: torch.device, dtype: torch.dtype, noise: Callable[[tuple[int, ...], torch.dtype], torch.Tensor]):
        cfg = high.config
        head_dim = cfg.dim // cfg.num_heads
        self.high, self.low, self.noise = high, low, noise
        self.context = context.to(device)
        self.reference = reference.to(device)
        self.dtype = dtype
        self.frame_len = frame_len(height, width)
        self.shape = (LATENT, height // 8, width // 8)
        self.tables = angles(head_dim, height // 16, width // 16, device)
        self.caches = [StepCache(cfg.num_layers, self.frame_len, cfg.num_heads, head_dim, device=device, dtype=dtype) for _ in range(STEPS)]
        self.t = [torch.tensor([t], dtype=torch.float32, device=device) for t in TIMESTEPS]

    @staticmethod
    def cache_bytes(model: LoxiModel, height: int, width: int, dtype: torch.dtype) -> int:
        cfg = model.config
        return STEPS * StepCache.nbytes(cfg.num_layers, frame_len(height, width), cfg.num_heads, cfg.dim // cfg.num_heads, dtype)

    def chunk(self, index: int, driving: torch.Tensor) -> torch.Tensor:
        """Chunk `index`'s latent `[16, f, h, w]` float32 from its driving latents `[16, f, h, w]` (f = 2 for chunk 0, else 1)."""
        start = 0 if index == 0 else index + 1
        f = 2 if start == 0 else 1
        c, h, w = self.shape
        latent = self.noise((c, f, h, w), self.dtype)
        freqs = call_freqs(self.tables, start, f, self.frame_len)
        driving = driving.to(self.dtype)
        for i in range(STEPS):
            t = self.t[i]
            model = self.high if float(t[0]) >= SWITCH else self.low
            parts = [self.reference.to(self.dtype), latent.to(self.dtype), driving] if start == 0 else [latent.to(self.dtype), driving]
            flow = model(torch.cat(parts, dim=1)[None], t, self.context, freqs, self.caches[i].layers(start))[0]
            copy_back(self.caches, i)
            flow = flow[:, 1:1 + f] if start == 0 else flow[:, :f]
            x0 = latent + (-flow) * (t[0] / 1000 - 0.0)
            nxt = self.t[i + 1][0] / 1000
            latent = (1 - nxt) * x0 + self.noise(tuple(x0.shape), x0.dtype) * nxt
        return latent
