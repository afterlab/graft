"""Harness file of the Z-Image family (families/zimage): tiny DiT files in the original layout (bf16, fp8, GGUF Q8_0, int8),
a tiny Qwen3 text encoder, a tiny FLUX-layout autoencoder, PEFT (split q/k/v) and kohya LoRAs, chains, dry loads of the
captured real headers (`$GRAFT_SCRATCH_DIR/headers/zimage/*.header.json`: Turbo int8 / ConvRot, Turbo nvfp4, Base int8).
"""

from __future__ import annotations

from pathlib import Path

NAME = "zimage"
PLUGIN = "python/plugins/graft-core-nodes"
# graft validate runs against real model folders (the tiny Qwen3 file has no registry subtype); see docs/families/zimage.md.
EXAMPLES: list[str] = []
DRY = ("model", "int8")
MODEL_FOLDER = "zimage"
SIZE = 64
# Tiny network: 64 wide, 4 heads of 16 (RoPE axes 4/6/6), 2 refiner + 3 joint blocks; captions 64 wide (the tiny Qwen3).
DIM, HEADS, LAYERS, REFINERS, FFN, CAP = 64, 4, 3, 2, 128, 64
AE_WIDTHS, AE_BLOCKS = (32, 32, 64, 64), 1  # four levels: 8x downscale, like the FLUX.1 autoencoder

_RUNS = ("base", "lora0", "lora1", "kohya1", "fp8", "gguf", "int8", "cfg", "img2img")
SHAPES = {name: {"decode.image": (1, SIZE, SIZE, 3), "sample.latent": (1, 16, SIZE // 8, SIZE // 8)} for name in _RUNS}
EQUAL = [("base", "decode.image", "lora0", "decode.image")]
DIFFERENT = [("base", "decode.image", "lora1", "decode.image"), ("base", "decode.image", "kohya1", "decode.image"),
             ("base", "decode.image", "cfg", "decode.image"), ("base", "cond.conditioning", "base", "neg.conditioning")]


def tiny_shapes() -> dict[str, tuple[int, ...]]:
    from graft_core.families.zimage.config import ZImageConfig
    from graft_core.families.zimage.network import ZImageDiT
    from graft_core.loading.meta import empty_module

    cfg = ZImageConfig(dim=DIM, layers=LAYERS, refiners=REFINERS, heads=HEADS, ffn=FFN, cap_dim=CAP, t_mid=128, adaln=DIM)
    return {k: tuple(v.shape) for k, v in empty_module(lambda: ZImageDiT(cfg)).state_dict().items()}


def ae_shapes(widths: tuple[int, ...] = AE_WIDTHS, blocks: int = AE_BLOCKS, z: int = 16) -> dict[str, tuple[int, ...]]:
    """The FLUX.1 autoencoder's LDM key layout (no quant convs) at the given level widths."""
    out: dict[str, tuple[int, ...]] = {}

    def conv(name: str, o: int, i: int, k: int = 3) -> None:
        out[f"{name}.weight"], out[f"{name}.bias"] = (o, i, k, k), (o,)

    def norm(name: str, c: int) -> None:
        out[f"{name}.weight"], out[f"{name}.bias"] = (c,), (c,)

    def resnet(name: str, i: int, o: int) -> None:
        norm(f"{name}.norm1", i)
        conv(f"{name}.conv1", o, i)
        norm(f"{name}.norm2", o)
        conv(f"{name}.conv2", o, o)
        if i != o:
            conv(f"{name}.nin_shortcut", o, i, 1)

    def mid(side: str, c: int) -> None:
        resnet(f"{side}.mid.block_1", c, c)
        norm(f"{side}.mid.attn_1.norm", c)
        for p in ("q", "k", "v", "proj_out"):
            conv(f"{side}.mid.attn_1.{p}", c, c, 1)
        resnet(f"{side}.mid.block_2", c, c)

    n, top = len(widths), widths[-1]
    conv("encoder.conv_in", widths[0], 3)
    c = widths[0]
    for i, w in enumerate(widths):
        for j in range(blocks):
            resnet(f"encoder.down.{i}.block.{j}", c, w)
            c = w
        if i != n - 1:
            conv(f"encoder.down.{i}.downsample.conv", w, w)
    mid("encoder", top)
    norm("encoder.norm_out", top)
    conv("encoder.conv_out", 2 * z, top)
    conv("decoder.conv_in", top, z)
    mid("decoder", top)
    c = top
    for i in reversed(range(n)):
        w = widths[i]
        for j in range(blocks + 1):
            resnet(f"decoder.up.{i}.block.{j}", c, w)
            c = w
        if i != 0:
            conv(f"decoder.up.{i}.upsample.conv", w, w)
    norm("decoder.norm_out", widths[0])
    conv("decoder.conv_out", 3, widths[0])
    return out


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.text_check import tiny_model, write_layouts
    from graft_core_dev.tiny import writers

    weights = writers.seeded(tiny_shapes(), seed, scale=0.05)
    gen = torch.Generator().manual_seed(seed + 1)
    peft, kohya = {}, {}
    rank = 4
    for module, (o, i) in {"layers.0.attention.to_q": (DIM, DIM), "layers.0.attention.to_v": (DIM, DIM),
                           "layers.1.attention.to_out.0": (DIM, DIM), "layers.2.feed_forward.w1": (FFN, DIM),
                           "context_refiner.0.attention.to_k": (DIM, DIM), "noise_refiner.1.adaLN_modulation.0": (4 * DIM, DIM)}.items():
        peft[f"diffusion_model.{module}.lora_A.default.weight"] = torch.randn(rank, i, generator=gen) * 0.3
        peft[f"diffusion_model.{module}.lora_B.default.weight"] = torch.randn(o, rank, generator=gen) * 0.3
    for module, (o, i) in {"layers_1_attention_qkv": (3 * DIM, DIM), "layers_0_attention_to_out_0": (DIM, DIM),
                           "noise_refiner_0_feed_forward_w2": (DIM, FFN)}.items():
        kohya[f"lora_unet_{module}.lora_down.weight"] = torch.randn(rank, i, generator=gen) * 0.3
        kohya[f"lora_unet_{module}.lora_up.weight"] = torch.randn(o, rank, generator=gen) * 0.3
        kohya[f"lora_unet_{module}.alpha"] = torch.tensor(float(rank))
    te = write_layouts("qwen3", tiny_model("qwen3", seed=seed + 2), root / "te")["hf"]
    return {
        "model": writers.write_safetensors(root / "tiny-zimage-turbo-bf16.safetensors", weights, dtype=torch.bfloat16),
        "fp8": writers.write_fp8(root / "tiny-zimage-turbo-fp8.safetensors", weights),
        "gguf": writers.write_gguf_q8_0(root / "tiny-zimage-turbo-Q8_0.gguf", weights, arch="lumina2"),
        "int8": writers.write_quantized(root / "tiny-zimage-turbo-int8.safetensors", weights, "int8"),
        "te": te,
        "vae": writers.write_safetensors(root / "tiny-flux-ae.safetensors", writers.seeded(ae_shapes(), seed + 3, scale=0.05)),
        "lora": writers.write_safetensors(root / "tiny-zimage-peft-lora.safetensors", peft, dtype=torch.bfloat16),
        "kohya": writers.write_safetensors(root / "tiny-zimage-kohya-lora.safetensors", kohya, dtype=torch.float32),
    }


def _file(path: Path, kind: str, arch: str | None = "zimage") -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, **({"arch": arch} if arch else {})}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(role: str = "model", variant: str = "auto", **extra) -> dict:
        return {"id": "load", "node": "LoadZImageModel", "inputs": {"file": _file(files[role], "diffusion_model"), "variant": variant, **extra}}

    def lora(role: str, strength: float) -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": _file(files[role], "lora"),
                                                             "strength_model": strength, "strength_clip": 0.0}}

    te = {"id": "te", "node": "LoadTextEncoder", "inputs": {"file": _file(files["te"], "text_encoder", None), "family": "zimage"}}
    vae = {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae", "flux1"), "family": "zimage"}}
    empty = {"id": "empty", "node": "EmptyLatent", "inputs": {"arch": "zimage", "preset": "custom", "width": SIZE, "height": SIZE, "batch": 1}}

    def rest(model: str, *, cfg: float = 1.0, latent: str = "empty.latent", denoise: float = 1.0) -> list[dict]:
        return [
            te,
            {"id": "cond", "node": "TextEncodeZImage", "inputs": {"clip": {"$from": "te.clip"}, "text": "a red fox in the snow, \"FOX\" on a sign"}},
            {"id": "neg", "node": "TextEncodeZImage", "inputs": {"clip": {"$from": "te.clip"}, "text": ""}},
            vae,
            {"id": "sample", "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": {"$from": "cond.conditioning"},
                                                           "negative": {"$from": "neg.conditioning"}, "latent": {"$from": latent}, "seed": 7,
                                                           "steps": 3, "cfg": cfg, "sampler": "euler", "scheduler": "simple",
                                                           "denoise": denoise}},
            {"id": "decode", "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": "sample.latent"},
                                                             "tiled": False, "tile_size": 512, "overlap": 64}},
        ]

    img2img = [load(), empty, *rest("load.model")[:4],
               {"id": "src", "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": "empty.latent"},
                                                             "tiled": False, "tile_size": 512, "overlap": 64}},
               {"id": "enc", "node": "VAEEncode", "inputs": {"vae": {"$from": "vae.vae"}, "image": {"$from": "src.image"}, "tiled": False,
                                                             "tile_size": 512}},
               *rest("load.model", latent="enc.latent", denoise=0.6)[4:]]
    return {
        "base": [load(), empty, *rest("load.model")],
        "lora0": [load(), lora("lora", 0.0), empty, *rest("lora.model")],
        "lora1": [load(), lora("lora", 1.0), empty, *rest("lora.model")],
        "kohya1": [load(), lora("kohya", 1.0), empty, *rest("lora.model")],
        "fp8": [load("fp8"), empty, *rest("load.model")],
        "gguf": [load("gguf"), empty, *rest("load.model")],
        "int8": [load("int8"), empty, *rest("load.model")],
        "cfg": [load(variant="base", cfg_normalization=1.0, cfg_truncation=0.9), empty, *rest("load.model", cfg=5.0)],
        "img2img": img2img,
    }


def dry(header: dict):
    """The DiT on meta, built from the header's shapes (prefixes stripped, diffusers names converted)."""
    from graft_core_dev.tiny.dry import dry_load

    def table(shapes):
        from graft_core.families.zimage.checkpoint import original_shapes, strip

        s, _ = strip(dict(shapes))
        return original_shapes(s) if any(k.endswith(".attention.to_q.weight") for k in s) else s

    def build(shapes):
        from graft_core.families.zimage.config import config_from_shapes
        from graft_core.families.zimage.network import ZImageDiT

        return ZImageDiT(config_from_shapes(table(shapes)))

    return dry_load(header, build, table)
