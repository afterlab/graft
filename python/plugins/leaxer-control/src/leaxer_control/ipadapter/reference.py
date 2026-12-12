"""Reference images to IP-Adapter tokens: preparation for the vision encoder, encoding, projection, uncond tokens and
the combination of several references (contract control-media.md section 4.3).

- Preparation: `center` scales the short side to the encoder's input size and crops the middle; `pad` pads to a
  square with the CLIP mean colour (zero after normalisation, so the padding carries no content) and scales;
  `stretch` scales to the square. Bicubic with antialiasing in float, then CLIP normalisation. The input size is the
  encoder config's `image_size` (224 for the ViT-H / ViT-L/14 releases, 336 for the 336 px ones).
- Encoding: base adapters take the projected image embedding (`image_embeds`), plus adapters the penultimate
  hidden states (all patch tokens and the class token).
- Uncond: plus adapters encode an all-zero encoder input (the reference implementation's zero image), base adapters
  take zero embeddings. With `noise` > 0 the uncond input is `noise` x a fixed-seed Gaussian image in the
  encoder's normalised space instead of zeros (both kinds then encode it).
- Combination: every reference is projected to its own tokens, scaled by its weight, then `concat` joins them
  along the token axis (`n` x tokens), `average` takes the weighted sum divided by the reference count and
  `norm_average` the weighted sum divided by the weight sum. The uncond side repeats per reference for `concat`.
"""

from __future__ import annotations

import leaxer as lx
import torch
import torch.nn.functional as F

CROPS = ("center", "pad", "stretch")
COMBINES = ("concat", "average", "norm_average")
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
NOISE_SEED = 0


def _resize(x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if tuple(x.shape[-2:]) == (height, width):
        return x
    return F.interpolate(x, size=(height, width), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)


def prepare(images: torch.Tensor, size: int, crop: str) -> torch.Tensor:
    """`[N, H, W, 3]` 0..1 -> `[N, 3, size, size]` normalised for a CLIP vision encoder."""
    if crop not in CROPS:
        raise lx.UserError(f"crop must be one of {list(CROPS)}, got {crop!r}")
    x = images.permute(0, 3, 1, 2).float()
    h, w = x.shape[-2:]
    mean = torch.tensor(CLIP_MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    if crop == "center":
        s = size / min(h, w)  # long side truncated, as the reference CLIP image processor sizes it
        nh, nw = (size, max(size, int(w * s))) if h <= w else (max(size, int(h * s)), size)
        x = _resize(x, nh, nw)
        y0, x0 = (nh - size) // 2, (nw - size) // 2
        x = x[..., y0:y0 + size, x0:x0 + size]
    elif crop == "pad":
        side = max(h, w)
        canvas = mean.expand(x.shape[0], 3, side, side).clone()
        y0, x0 = (side - h) // 2, (side - w) // 2
        canvas[..., y0:y0 + h, x0:x0 + w] = x
        x = _resize(canvas, size, size)
    else:
        x = _resize(x, size, size)
    std = torch.tensor(CLIP_STD, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def encode(encoder: torch.nn.Module, pixels: torch.Tensor, plus: bool) -> torch.Tensor:
    """Image embeds `[N, proj]` (base) or penultimate hidden states `[N, tokens, hidden]` (plus), float32."""
    dtype = next(encoder.parameters()).dtype
    out = encoder(pixel_values=pixels.to(dtype), output_hidden_states=plus)
    return (out.hidden_states[-2] if plus else out.image_embeds).float()


def uncond_input(size: int, noise: float, device: torch.device) -> torch.Tensor:
    """The encoder input of the uncond side: zeros, or `noise` x a fixed-seed Gaussian image (module docstring)."""
    if noise <= 0.0:
        return torch.zeros(1, 3, size, size, device=device)
    g = torch.Generator(device="cpu").manual_seed(NOISE_SEED)
    return (noise * torch.randn(1, 3, size, size, generator=g)).to(device)


def project(proj: torch.nn.Module, embeds: torch.Tensor) -> torch.Tensor:
    dtype = next(proj.parameters()).dtype
    return proj(embeds.to(dtype)).float()


def parse_weights(text: str, count: int) -> list[float]:
    """Per-reference weights from `image_weights` (comma separated; empty = all 1; one value repeats)."""
    parts = [p.strip() for p in (text or "").replace(";", ",").split(",") if p.strip()]
    if not parts:
        return [1.0] * count
    try:
        values = [float(p) for p in parts]
    except ValueError:
        raise lx.UserError(f"image_weights must be comma-separated numbers, got {text!r}") from None
    if len(values) == 1:
        return values * count
    if len(values) != count:
        raise lx.UserError(f"image_weights has {len(values)} values for {count} reference image(s)")
    return values


def combine(tokens: torch.Tensor, uncond: torch.Tensor, weights: list[float], mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """`[N, k, dim]` reference tokens and `[1, k, dim]` uncond tokens -> `(positive, negative)` `[1, n, dim]`."""
    if mode not in COMBINES:
        raise lx.UserError(f"combine must be one of {list(COMBINES)}, got {mode!r}")
    w = torch.tensor(weights, dtype=tokens.dtype, device=tokens.device).view(-1, 1, 1)
    scaled = tokens * w
    n = tokens.shape[0]
    if mode == "concat":
        return scaled.reshape(1, -1, tokens.shape[-1]), uncond.repeat(1, n, 1)
    total = float(sum(weights)) if mode == "norm_average" else float(n)
    if abs(total) < 1e-8:
        raise lx.UserError("norm_average needs image_weights that do not sum to zero")
    return scaled.sum(dim=0, keepdim=True) / total, uncond
