"""MiniMax H3 video VAE (f16 t4, 24 latent channels): causal 3-D CNN encoder, non-causal ViT decoder.

`17n+5` pixel frames encode to `5n+2` latent frames: the encoder takes 17-frame clips (the last frame repeated up to a whole
clip) and the 3 trailing latents of the whole video are dropped; the decoder mirrors that chunking and cross-fades the
5 pixel frames neighbouring chunks share. Spatial tiling (256 px tiles, 64 px minimum overlap) is on by default because
the released model's outputs are the tiled ones. Pixels are ImageNet-normalised RGB inside, latents are normalised with
the per-channel statistics of the file's metadata. The 24-layer decoder variant (`decoder.blocks.*`, no mask token)
shares the encoder and the latent statistics and loads the same way.

Ported from diffusers `autoencoder_kl_minimax_h3.py` and the MiniMax H3 modular pipeline (Apache-2.0, Copyright The
MiniMax and HuggingFace Teams; configs/minimax_h3/SOURCE.md).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.h3 import vae_parts as P

VAE_ID = "h3_video"
LOADER = "graft_core.h3_video_vae"
SPATIAL, TEMPORAL = 16, 4
CLIP_LENGTH, TOKEN_DROP = 17, 3
PRE_PAD = (-CLIP_LENGTH) % TEMPORAL  # 3 pixel frames the decoder emits in front of every clip
CHUNK = math.ceil(CLIP_LENGTH / TEMPORAL)  # 5 latent frames per encoded clip
TOKEN_OVERLAP = (-TOKEN_DROP) % CHUNK  # 2
FRAME_OVERLAP = max(TOKEN_OVERLAP * TEMPORAL - PRE_PAD, 0)  # 5
META_KEY = "minimax_h3_video_vae"
CONDITION_SEED = 42  # the released conditioning recipe samples the posterior under this seed

LATENTS_MEAN = (0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075, -0.2727581858634949,
                -1.3675414323806763, -0.2553254961967468, -0.26907554268836975, -0.5376840829849243, -0.0464097298681736,
                0.6657370328903198, 0.19690127670764923, -0.5460608005523682, -0.4035342037677765, -0.23683024942874908,
                0.25928452610969543, -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
                -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264)
LATENTS_STD = (1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037, 1.5636216402053833,
               2.194143533706665, 0.9653137922286987, 1.0569885969161987, 0.841948926448822, 0.7729952931404114,
               1.8955937623977661, 0.946841835975647, 0.7996809482574463, 0.44988900423049927, 0.7197399735450745,
               0.6936293244361877, 2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
               3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523)

# Decoder weights that run in the compute dtype; everything else (encoder, norms, scales, 1x1 convs) stays float32.
COMPUTE = (".to_qkv.", ".to_out.", ".ff.w1.", ".ff.w2.", "decoder.x_embedder.", "decoder.proj_out.", "decoder.register_tokens",
           "decoder.mask_token")
QUANT_SUFFIXES = (".weight_scale", ".comfy_quant", ".input_scale", ".scale_weight")


# Stay: a frame count that is not 17n+5 is padded to a whole clip here (`video_frames` rounds it to the rule), and latents that are not
# 5n+2 decode to a partial last clip.
def latent_frames(frames: int) -> int:
    """Latent frames of a clip of `frames` pixel frames (`17n+5` -> `5n+2`; one frame is one latent)."""
    return 1 if frames <= 1 else math.ceil(frames / CLIP_LENGTH) * CHUNK - TOKEN_DROP


def pixel_frames(latents: int) -> int:
    """Pixel frames a decode of `latents` latent frames returns (`5n+2` -> `17n+5`)."""
    if latents <= 1:
        return 1
    n, rest = divmod(latents - 2, CHUNK)
    return CLIP_LENGTH * n + 5 + (rest * TEMPORAL if rest else 0)


class H3VideoVAE(nn.Module):
    spatial = SPATIAL

    def __init__(self, enc: dict, dec: dict):
        super().__init__()
        latent = dec["latent"]
        self.encoder = P.Encoder3d(**enc)
        self.quant_conv = nn.Conv3d(2 * latent, 2 * latent, 1)
        self.post_quant_conv = nn.Conv3d(latent, latent, 1)
        self.decoder = P.ViTDecoder(**dec)
        self.register_buffer("latents_mean", torch.tensor(LATENTS_MEAN[:latent]))
        self.register_buffer("latents_std", torch.tensor(LATENTS_STD[:latent]))

    # -- encode ----------------------------------------------------------------------------------------------------
    def _clip(self, x: torch.Tensor, tile: int, overlap: int, check) -> torch.Tensor:
        return P.tiled(lambda t: self.quant_conv(self.encoder(t)), x, tile=tile, overlap=overlap, ratio=SPATIAL, scale=1, check=check)

    def moments(self, x: torch.Tensor, *, tile: int = P.TILE, overlap: int = P.TILE_OVERLAP, check=None) -> torch.Tensor:
        """ImageNet-normalised `[1, 3, F, H, W]` -> posterior moments `[1, 2C, T, h, w]`."""
        frames = x.shape[2]
        if frames == 1:
            return self._clip(x, tile, overlap, check)
        if frames % CLIP_LENGTH:
            x = torch.cat([x, x[:, :, -1:].expand(-1, -1, (-frames) % CLIP_LENGTH, -1, -1)], dim=2)
        out = torch.cat([self._clip(x[:, :, i:i + CLIP_LENGTH], tile, overlap, check) for i in range(0, x.shape[2], CLIP_LENGTH)], dim=2)
        return out[:, :, :-TOKEN_DROP] if TOKEN_DROP else out

    # -- decode ----------------------------------------------------------------------------------------------------
    def _decode_clip(self, z: torch.Tensor, tile: int, overlap: int, check) -> torch.Tensor:
        def run(t):
            return self.decoder(self.post_quant_conv(t.to(self.post_quant_conv.weight.dtype)), check).float()

        return P.tiled(run, z, tile=tile, overlap=overlap, ratio=SPATIAL, scale=SPATIAL, check=check)

    def frames(self, z: torch.Tensor, *, tile: int = P.TILE, overlap: int = P.TILE_OVERLAP, check=None) -> torch.Tensor:
        """Denormalised latents `[1, C, T, h, w]` -> ImageNet-normalised pixels `[1, 3, F, H, W]`."""
        if z.shape[2] == 1:  # a single-frame latent (a keyframe): the clip's last pixel frame
            return self._decode_clip(z, tile, overlap, check)[:, :, PRE_PAD:]
        tokens = z.shape[2] + TOKEN_DROP
        pad = (-tokens) % CHUNK
        chunks = (tokens + pad) // CHUNK - int(TOKEN_DROP > 0)
        if pad:
            z = torch.cat([z, z[:, :, -1:].expand(-1, -1, pad, -1, -1)], dim=2)
        span = CHUNK * TEMPORAL
        out, carry = [], None
        for i in range(chunks):
            clip = self._decode_clip(z[:, :, i * CHUNK: i * CHUNK + CHUNK + TOKEN_OVERLAP], tile, overlap, check)
            for j in range(int(TOKEN_DROP > 0) + 1):
                part = clip[:, :, j * span:(j + 1) * span][:, :, PRE_PAD:]
                if j == 0:
                    out.append(part if carry is None else P.blend(carry, part, FRAME_OVERLAP, -3))
                else:
                    carry = part
        if carry is not None:
            out.append(carry)
        video = torch.cat(out, dim=2)
        if pad:
            tail = CLIP_LENGTH % TEMPORAL
            before = z.shape[2] - pad
            cut = sum(tail if tail and (before + k) % CHUNK == 0 else TEMPORAL for k in range(pad))
            video = video[:, :, :-cut]
        return video


def _pixel_stats(device) -> tuple[torch.Tensor, torch.Tensor]:
    return (torch.tensor(P.IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1), torch.tensor(P.IMAGENET_STD, device=device).view(1, 3, 1, 1, 1))


def encode(module: H3VideoVAE, pixels: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check: Callable | None = None,
           seed: int | None = None, **_: Any) -> torch.Tensor:
    """Pixels 0..1 `[B, 3, F, H, W]` (or `[B, 3, H, W]`, one frame each) -> normalised latents `[B, C, T, h, w]`.

    The posterior mean by default; `seed` samples the posterior and rounds it to float16 first, the released recipe
    for keyframe and reference conditioning (`encode_condition`)."""
    dev = g.module_device(module)
    x = pixels if pixels.ndim == 5 else pixels.unsqueeze(2)
    mean, std = _pixel_stats(dev)
    x = (x.to(dev, torch.float32) - mean) / std
    tile, overlap = P.tile_geometry(tile, overlap, SPATIAL)
    moments = torch.cat([module.moments(xi, tile=tile, overlap=overlap, check=check) for xi in x.split(1)])
    mu, logvar = moments.chunk(2, dim=1)
    if seed is None:
        z = mu
    else:
        noise = torch.randn(mu.shape, generator=torch.Generator().manual_seed(int(seed)), dtype=mu.dtype).to(dev)
        z = (mu + torch.exp(0.5 * logvar.clamp(-30.0, 20.0)) * noise).half().float()
    return (z - module.latents_mean.view(1, -1, 1, 1, 1)) / module.latents_std.view(1, -1, 1, 1, 1)


def encode_condition(module: H3VideoVAE, pixels: torch.Tensor, *, seed: int = CONDITION_SEED, check: Callable | None = None) -> torch.Tensor:
    """Keyframes and visual references the way the released model was conditioned: sampled posterior, float16-rounded."""
    return encode(module, pixels, seed=seed, check=check)


def decode(module: H3VideoVAE, samples: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check: Callable | None = None,
           **_: Any) -> torch.Tensor:
    """Normalised latents `[B, C, T, h, w]` -> pixels 0..1 `[B, 3, F, H, W]`."""
    dev = g.module_device(module)
    z = samples.to(dev, torch.float32)
    if z.ndim == 4:
        z = z.unsqueeze(2)
    z = z * module.latents_std.view(1, -1, 1, 1, 1) + module.latents_mean.view(1, -1, 1, 1, 1)
    tile, overlap = P.tile_geometry(tile, overlap, SPATIAL)
    video = torch.cat([module.frames(zi, tile=tile, overlap=overlap, check=check) for zi in z.split(1)])
    mean, std = _pixel_stats(dev)
    return (video * std + mean).clamp(0, 1)


def decode_workspace(shape: tuple[int, ...], module: nn.Module | None = None) -> int:
    """Bytes a decode of a `[B, C, T, h, w]` latent needs beside the weights: one tile in work and the clip's float32 frames,
    which are joined and scaled on the device. Measured at 124 to 243 frames of 640x384 and 1344x768: the allocator holds 5 to 6
    times the frames."""
    frames = pixel_frames(shape[2]) if len(shape) == 5 else 1
    return 400_000_000 + 6 * shape[0] * frames * 3 * 4 * shape[-2] * shape[-1] * SPATIAL * SPATIAL


# ---- file side -----------------------------------------------------------------------------------------------------


def _split(shapes: dict, prefix: str) -> dict:
    return {k[len(prefix):]: v for k, v in shapes.items() if k.startswith(prefix)}


def configs(shapes: dict[str, tuple[int, ...]], *, axes: int = 3) -> tuple[dict, dict]:
    """(encoder, decoder) configs from a file's shapes (VAE prefix stripped)."""
    return P.encoder_config(_split(shapes, "encoder.")), P.decoder_config(P.decoder_names(_split(shapes, "decoder.")), axes=axes)


def kind_of(shapes: dict[str, tuple[int, ...]]) -> str | None:
    """"video" / "image" for a MiniMax H3 ViT-decoder VAE file, else None (from proj_out: 3 x 4 x 16 x 16 or 3 x 16 x 16)."""
    proj = shapes.get("decoder.proj_out.weight")
    if proj is None or "decoder.x_embedder.weight" not in shapes or "encoder.down.0.block.0.conv1.weight" not in shapes:
        return None
    return {3 * TEMPORAL * SPATIAL * SPATIAL: "video", 3 * SPATIAL * SPATIAL: "image"}.get(proj[0])


def detect(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    if kind_of(shapes) != "video":
        return None
    enc, dec = configs(shapes)
    return {"arch": "h3", "latent_channels": dec["latent"], "can_encode": True,
            "label": f"MiniMax H3 video VAE ({dec['layers']}-layer decoder)"}


def module_keys(state: dict) -> dict:
    """File names -> module names (`decoder.blocks.` of the 24-layer variant -> `decoder.transformer_blocks.`)."""
    return {("decoder.transformer_blocks." + k[len("decoder.blocks."):] if k.startswith("decoder.blocks.") else k): v for k, v in state.items()}


def file_stats(meta: dict, key: str) -> tuple[list[float], list[float]] | None:
    raw = meta.get(key)
    if not raw:
        return None
    try:
        d = json.loads(raw) if isinstance(raw, str) else raw
        return list(d["latents_mean"]), list(d["latents_std"])
    except (ValueError, KeyError, TypeError):
        return None


def assign(module: nn.Module, state: dict[str, torch.Tensor], compute: torch.dtype, *, name: str,
           compute_names: tuple[str, ...] = COMPUTE, skip: tuple[str, ...] = ("latents_mean", "latents_std")) -> nn.Module:
    """Assign a file's tensors to a module built on the meta device: compute-dtype weights for `compute_names`, float32
    for the rest. Quantised files go through the quantised-weights loader."""
    if any(k.endswith(QUANT_SUFFIXES) for k in state):
        from graft_core.components.quant import UnsupportedFormat
        from graft_core.loading.quant import load_quantized

        try:
            load_quantized(module, state, device="cpu", compute_dtype=compute, ignore_unexpected=skip)
        except (UnsupportedFormat, NotImplementedError, KeyError, ValueError, RuntimeError) as err:
            raise g.Unsupported(f"{name}: quantised VAE weights are not supported here ({err}); use the fp16 file") from err
        return module
    want = module.state_dict()
    missing = sorted(set(want) - set(state) - set(skip))
    unexpected = sorted(set(state) - set(want))
    if missing or unexpected:
        raise g.ModelLoadError(f"{name}: does not match the MiniMax H3 VAE layout (missing {missing[:3]}, unexpected {unexpected[:3]})")
    out = {}
    for key, ref in want.items():
        t = state.get(key, ref)
        if t.is_meta:
            continue
        dt = compute if any(n in key for n in compute_names) else torch.float32
        out[key] = t.to(dt) if t.is_floating_point() else t
    module.load_state_dict(out, strict=False, assign=True)
    return module


def read_state(path: str) -> tuple[dict[str, torch.Tensor], dict]:
    from graft_core.loading.state_dict import open_state_dict, read_header, select_prefix
    from graft_core.sdxl.loaders import VAE_PREFIXES

    _, meta = read_header(path)
    return module_keys(select_prefix(open_state_dict(path), VAE_PREFIXES)), meta


@g.model_loader(LOADER)
def load(descriptor: dict[str, Any]) -> H3VideoVAE:
    from graft_core.family.descriptor import torch_dtype

    state, meta = read_state(descriptor["path"])
    enc, dec = configs({k: tuple(v.shape) for k, v in state.items()})
    with torch.device("meta"):
        module = H3VideoVAE(enc, dec)
    module = assign(module, state, torch_dtype(descriptor.get("dtype", "bf16")), name=descriptor.get("name", "VAE"))
    stats = file_stats(meta, META_KEY)
    mean, std = stats if stats else (LATENTS_MEAN, LATENTS_STD)
    module.latents_mean = torch.tensor(mean[:dec["latent"]], dtype=torch.float32)
    module.latents_std = torch.tensor(std[:dec["latent"]], dtype=torch.float32)
    return module.eval().requires_grad_(False)
