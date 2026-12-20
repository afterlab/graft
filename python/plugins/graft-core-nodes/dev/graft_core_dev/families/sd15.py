"""Harness file of the SD 1.x family (families/sd15): tiny checkpoint, kohya LoRA, chains, captured-header dry loads.

The tiny checkpoint has the key names and layout of a real SD 1.5 file with every width scaled down (UNet /10, VAE /4, CLIP-L cut
to its first layer), as `sd15_shapes.json` beside this file lists them, and random seeded weights.
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "sd15"
PLUGIN = "python/plugins/graft-core-nodes"
EXAMPLES: list[str] = []
DRY = ("model",)
SIZE = 64

SHAPES = {name: {"decode.image": (1, SIZE, SIZE, 3)} for name in ("base", "bf16", "lora0", "lora1", "skip2", "img2img")}
EQUAL = [("base", "decode.image", "lora0", "decode.image")]
DIFFERENT = [("base", "decode.image", "lora1", "decode.image"), ("base", "cond.conditioning", "skip2", "cond.conditioning")]
SPARSE = {"model": {"kind": "checkpoint", "arch": "sd15"}, "lora": {"kind": "lora", "arch": "sd15"}}

_UNET = "model.diffusion_model."


def tiny_shapes() -> dict[str, tuple[int, ...]]:
    shapes = json.loads(Path(__file__).with_name("sd15_shapes.json").read_text(encoding="utf-8"))
    return {key: tuple(shape) for key, shape in shapes.items()}


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.tiny import writers

    weights = writers.seeded(tiny_shapes(), seed, scale=0.02)
    for key in weights:  # buffers of the original training code
        if "position_ids" in key:
            weights[key] = torch.arange(weights[key].numel(), dtype=torch.float32).reshape(weights[key].shape)
    gen = torch.Generator().manual_seed(seed + 1)
    rank = 4
    lora = {}
    for module, (out_dim, in_dim) in {"lora_unet_input_blocks_1_1_transformer_blocks_0_attn2_to_k": (32, 768),
                                      "lora_unet_input_blocks_1_1_transformer_blocks_0_attn1_to_q": (32, 32),
                                      "lora_te_text_model_encoder_layers_0_self_attn_q_proj": (768, 768)}.items():
        lora[f"{module}.lora_down.weight"] = torch.randn(rank, in_dim, generator=gen) * 0.3
        lora[f"{module}.lora_up.weight"] = torch.randn(out_dim, rank, generator=gen) * 0.3
        lora[f"{module}.alpha"] = torch.tensor(float(rank))
    return {
        "model": writers.write_safetensors(root / "tiny-sd15.safetensors", weights, dtype=torch.float16),
        "lora": writers.write_safetensors(root / "tiny-sd15-lora.safetensors", lora, dtype=torch.float32),
    }


def _file(path: Path, kind: str) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": "sd15"}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(dtype: str = "bf16") -> dict:
        return {"id": "load", "node": "LoadCheckpoint", "inputs": {"ckpt": _file(files["model"], "checkpoint"), "dtype": dtype,
                                                                  "prediction": "auto"}}

    def lora(strength: float) -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "clip": {"$from": "load.clip"},
                                                             "lora": _file(files["lora"], "lora"), "strength_model": strength,
                                                             "strength_clip": strength}}

    def rest(model: str, clip: str, *, denoise: float = 1.0, latent: str = "empty.latent") -> list[dict]:
        return [
            {"id": "cond", "node": "TextEncodeSD15", "inputs": {"clip": {"$from": clip}, "text": "a (red:1.2) cat, [blurry]", "weighting": "comfy"}},
            {"id": "neg", "node": "TextEncodeSD15", "inputs": {"clip": {"$from": clip}, "text": "", "weighting": "comfy"}},
            {"id": "sample", "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": {"$from": "cond.conditioning"},
                                                           "negative": {"$from": "neg.conditioning"}, "latent": {"$from": latent}, "seed": 7,
                                                           "steps": 3, "cfg": 5.0, "sampler": "euler_ancestral", "scheduler": "normal",
                                                           "denoise": denoise}},
            {"id": "decode", "node": "VAEDecode", "inputs": {"vae": {"$from": "load.vae"}, "latent": {"$from": "sample.latent"},
                                                             "tiled": False, "tile_size": 512, "overlap": 64}},
        ]

    empty = {"id": "empty", "node": "EmptyLatent", "inputs": {"arch": "sd15", "preset": "custom", "width": SIZE, "height": SIZE, "batch": 1}}
    skip = {"id": "skip", "node": "ClipSetLastLayer", "inputs": {"clip": {"$from": "load.clip"}, "last_layer": -2}}
    return {
        "base": [load(), empty, *rest("load.model", "load.clip")],
        "bf16": [load("bf16"), empty, *rest("load.model", "load.clip")],
        "lora0": [load(), lora(0.0), empty, *rest("lora.model", "lora.clip")],
        "lora1": [load(), lora(1.0), empty, *rest("lora.model", "lora.clip")],
        "skip2": [load(), skip, empty, *rest("load.model", "skip.clip")],
        "img2img": [load(), empty, *rest("load.model", "load.clip"),
                    {"id": "enc", "node": "VAEEncode", "inputs": {"vae": {"$from": "load.vae"}, "image": {"$from": "decode.image"},
                                                                  "tiled": False, "tile_size": 512}},
                    {"id": "sample2", "node": "Sampler", "inputs": {"model": {"$from": "load.model"}, "positive": {"$from": "cond.conditioning"},
                                                                    "negative": {"$from": "neg.conditioning"}, "latent": {"$from": "enc.latent"},
                                                                    "seed": 8, "steps": 3, "cfg": 5.0, "sampler": "euler",
                                                                    "scheduler": "normal", "denoise": 0.5}},
                    {"id": "decode2", "node": "VAEDecode", "inputs": {"vae": {"$from": "load.vae"}, "latent": {"$from": "sample2.latent"},
                                                                     "tiled": False, "tile_size": 512, "overlap": 64}}],
    }


def dry(header: dict):
    """The SD 1.x UNet on meta, built from the header's shapes, against the converter's names."""
    from graft_core_dev.tiny.dry import dry_load

    def shapes_of(shapes):
        return {k: tuple(v) for k, v in shapes.items()}

    def unet_state(shapes):
        from diffusers.loaders.single_file_utils import convert_ldm_unet_checkpoint
        import torch

        from graft_core.families.sd15 import checkpoint as ckpt

        s = shapes_of(shapes)
        probes = {k: torch.empty(v, device="meta") for k, v in s.items() if k.startswith(_UNET)}
        return ckpt.config_of(s), convert_ldm_unet_checkpoint(probes, ckpt.config_of(s))

    def build(shapes):
        from diffusers import UNet2DConditionModel

        config, _ = unet_state(shapes)
        return UNet2DConditionModel.from_config(config)

    def convert(shapes):
        _, converted = unet_state(shapes)
        return {k: tuple(v.shape) for k, v in converted.items()}

    return dry_load(header, build, convert)
