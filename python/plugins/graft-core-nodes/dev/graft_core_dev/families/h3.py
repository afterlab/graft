"""Harness file of the MiniMax H3 family (`python -m graft_core_dev.check_family h3`): the video, audio and H3-Image VAEs.

Tiny files in the published single-file layout: the video VAE (36-layer naming, fp16, latent statistics in the metadata),
the same weights in the 24-layer variant's naming (`decoder.blocks.*`, no mask token), the H3-Image VAE and the audio VAE
(fp32). Chains: picture -> H3-Image VAE encode -> decode, and picture -> video VAE encode (one frame) through the core
VAE nodes; both video namings must give the same latent. The audio VAE is loaded and dispatched (its encode and decode
run in the tiny differential check against diffusers, dev/graft_core_dev/families/h3_oracle.py).
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "h3"
PLUGIN = "python/plugins/graft-core-nodes"
MODEL_FOLDER = "vae"
EXAMPLES = ["examples/h3-image-vae-roundtrip.graft"]
DRY = ("video", "video_blocks", "image", "audio")
SIZE = 64
INPUT: dict[str, Path] = {}

ENC = {"widths": (32, 32, 32, 32, 32, 64), "layers": 1, "out_channels": 48}
DEC_VIDEO = {"latent": 24, "dim": 128, "layers": 2, "inner": 512, "patch": 16, "patch_t": 4, "axes": 3, "rope_ratio": 0.75, "registers": 4,
             "mask_token": True}
DEC_IMAGE = {**DEC_VIDEO, "patch_t": 1, "axes": 2, "rope_ratio": 0.5}
AUDIO = {"encoder_dim": 4, "latent_dim": 256, "latent_channels": 32, "decoder_dim": 256, "decoder_kernels": (9, 9, 4, 4, 4, 4, 4)}

SHAPES = {"image": {"enc.latent": (1, 24, 4, 4), "dec.image": (1, SIZE, SIZE, 3)},
          "video": {"enc.latent": (1, 24, 1, 4, 4)}, "video_blocks": {"enc.latent": (1, 24, 1, 4, 4)}}
EQUAL = [("video", "enc.latent", "video_blocks", "enc.latent")]
# Plugin-rule files: until the scan applies plugin rules no built-in rule may claim them.
SPARSE = {"video": {"kind": "unknown"}, "image": {"kind": "unknown"}, "audio": {"kind": "unknown"}}


def jitter(module, seed: int):
    """Default init plus random norms, layer scales and register tokens (zeros or ones would hide whole paths)."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            leaf = name.rsplit(".", 1)[-1]
            if leaf in ("scale1", "scale2", "register_tokens", "mask_token", "q_bias", "v_bias"):
                p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
            elif p.ndim == 1 and ("norm" in name or leaf in ("alpha", "beta")):
                base = 0.0 if leaf in ("bias", "beta") or (leaf == "alpha" and "act" in name) else 1.0
                p.copy_(base + torch.randn(p.shape, generator=gen) * 0.1)
            elif leaf == "alpha":  # Snake alpha [1, C, 1]
                p.copy_(1.0 + torch.rand(p.shape, generator=gen))
    return module


def _ordered() -> None:
    """Import the plugin's node modules the way the worker does (manifest.collect, glob order) before importing a family
    module directly: declarations (arch choices, model rules) are recorded in first-import order, and the node host
    compares their hash with the manifest's."""
    from graft import manifest

    manifest.collect(Path(__file__).resolve().parents[3])


def modules(seed: int):
    import torch

    _ordered()
    from graft_core.families.h3 import audio_vae, video_vae
    from graft_core.families.h3_image import vae as image_vae

    torch.manual_seed(seed)
    return (jitter(video_vae.H3VideoVAE(ENC, DEC_VIDEO), seed), jitter(image_vae.H3ImageVAE(ENC, DEC_IMAGE), seed + 1),
            jitter(audio_vae.H3AudioVAE(AUDIO), seed + 2))


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import numpy as np
    import torch
    from PIL import Image

    _ordered()
    from graft_core.families.h3 import audio_vae, video_vae
    from graft_core_dev.tiny import writers

    video, image, audio = modules(seed)
    vstate = video.state_dict()
    stats = {"latents_mean": list(video_vae.LATENTS_MEAN), "latents_std": list(video_vae.LATENTS_STD)}
    astats = {"latents_mean": list(audio_vae.LATENTS_MEAN), "latents_std": list(audio_vae.LATENTS_STD), "sample_rate": 32000}
    blocks = {("decoder.blocks." + k[len("decoder.transformer_blocks."):] if k.startswith("decoder.transformer_blocks.") else k): v
              for k, v in vstate.items() if k != "decoder.mask_token"}
    files = {
        "video": writers.write_safetensors(root / "tiny_h3_video_vae_fp16.safetensors", vstate, dtype=torch.float16,
                                           metadata={video_vae.META_KEY: json.dumps(stats)}),
        "video_blocks": writers.write_safetensors(root / "tiny_h3_video_vae_24l_fp16.safetensors", blocks, dtype=torch.float16,
                                                  metadata={video_vae.META_KEY: json.dumps(stats)}),
        "image": writers.write_safetensors(root / "tiny_h3_image_vae_fp16.safetensors",
                                           {k: v for k, v in image.state_dict().items() if not k.startswith("latents_")}, dtype=torch.float16),
        "audio": writers.write_safetensors(root / "tiny_h3_audio_vae_fp32.safetensors", audio.state_dict(), dtype=torch.float32,
                                           metadata={audio_vae.META_KEY: json.dumps(astats)}),
    }
    gen = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    pic = np.stack([xx * 4, yy * 4, (xx + yy) * 2], -1) + gen.integers(0, 32, (SIZE, SIZE, 3))
    INPUT["picture"] = root.parent / "input" / "picture.png"
    INPUT["picture"].parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8)).save(INPUT["picture"])
    return files


def _file(path: Path) -> dict:
    return {"path": str(path), "name": path.name, "kind": "vae", "arch": "h3"}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    pic = {"id": "pic", "node": "LoadImage", "inputs": {"file": {"path": str(INPUT["picture"])}}}

    def load(role, arch="h3"):
        return {"id": "vae", "node": "LoadVAE", "inputs": {"vae": {**_file(files[role]), "arch": arch}, "dtype": "fp32"}}

    enc = {"id": "enc", "node": "VAEEncode", "inputs": {"vae": {"$from": "vae.vae"}, "image": {"$from": "pic.image"}, "tiled": False}}
    dec = {"id": "dec", "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": "enc.latent"}, "tiled": False}}
    return {
        "image": [pic, load("image", "h3_image"), enc, dec],
        "video": [pic, load("video"), enc],
        "video_blocks": [pic, load("video_blocks"), enc],
        "audio": [load("audio")],
    }


QUANT = (".weight_scale", ".comfy_quant", ".input_scale")


def dry(header: dict):
    """The VAE the header describes, built on meta from its shapes. Quantised files: the key layout is checked against the
    network with the scale tensors set aside; their storage format is the quantised-weights loader's to read."""
    _ordered()
    from graft_core.families.h3 import audio_vae, video_vae
    from graft_core.families.h3_image import vae as image_vae
    from graft_core_dev.tiny.dry import Info, dry_load

    quant = sorted({k.rsplit(".", 1)[0] for k in header if k.endswith(QUANT)})
    plain = {k: (Info("F16", tuple(v.shape)) if getattr(v, "dtype", "") in ("I8", "U8") else v) for k, v in header.items()
             if not k.endswith(QUANT)}
    shapes = {k: tuple(v.shape) for k, v in plain.items()}
    kind = video_vae.kind_of(shapes) or ("audio" if audio_vae.detect(shapes) else None)

    def build(s):
        if kind == "audio":
            return audio_vae.H3AudioVAE(audio_vae.config(s))
        enc, dec = video_vae.configs(s, axes=3 if kind == "video" else 2)
        return (video_vae.H3VideoVAE if kind == "video" else image_vae.H3ImageVAE)(enc, dec)

    def convert(s):
        s = video_vae.module_keys(s)
        if "latents_mean" not in s and kind == "image":  # the H3-Image file carries no statistics (the buffers are not read)
            s = {**s, "latents_mean": (24,), "latents_std": (24,)}
        return s

    if kind is None:
        from graft_core_dev.tiny.dry import DryReport

        return DryReport(error="not a MiniMax H3 VAE layout")
    report = dry_load(plain, build, convert)
    if quant:
        report.formats = {**report.formats, "fp16": report.formats.get("fp16", 0) - len(quant), "int8 (comfy_quant)": len(quant)}
    return report
