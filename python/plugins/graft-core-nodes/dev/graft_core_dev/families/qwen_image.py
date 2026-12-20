"""Harness file of the Qwen-Image family (families/qwen_image): tiny transformer with the real (diffusers) names in bf16,
comfy_quant fp8 under the ComfyUI `model.diffusion_model.` prefix and GGUF Q8_0 (bare names, as the GGUF releases), a
tiny Qwen2.5-VL text encoder, a tiny Wan 2.1 / Qwen-Image VAE, and one LoRA written in three schemes with the same
tensors (bare names with lora_down / lora_up / alpha as the Lightning LoRAs, kohya `lora_unet_` underscored, PEFT
`diffusion_model.` lora_A / lora_B), so equal outputs prove each scheme maps. Chains: true CFG 2 (the release samples at 4; 2 keeps the bf16 drift between attention kernels inside the
attention check's tolerance on this random net), CFG 1, LoRA 0 / 1 in
each scheme, the quantised copies, image to image and a hires pass.

Edit and Layered (IB2): a tiny Qwen2.5-VL with a vision tower (vision_check's), a fixed PNG as the edit pictures (one
with Edit 2509, two with Edit 2511 and its t = 0 reference modulation; both prompts encoded with the pictures, the references VAE-encoded by the edit node), and a tiny Layered transformer (the layer embedding) with a tiny
RGBA VAE: the PNG split into 1 layer at the 640 bucket, sampled with the linear-shift hook and
decoded to RGBA layers.
"""

from __future__ import annotations

from pathlib import Path

NAME = "qwen_image"
PLUGIN = "python/plugins/graft-core-nodes"
EXAMPLES: list[str] = []  # the examples name the real files: validated against a real model root (see the status line)
DRY = ("model", "fp8", "gguf", "layered")
MODEL_FOLDER = "qwen_image"
SIZE = 64  # pixels: an 8 x 8 latent, 4 x 4 packed tokens

_IMAGE = {"decode.image": (1, SIZE, SIZE, 3)}
SHAPES = {name: _IMAGE for name in ("base", "cfg1", "lora0", "lora1", "kohya1", "peft1", "fp8", "gguf")}
SHAPES["img2img"] = {"decode2.image": (1, SIZE, SIZE, 3)}
SHAPES["hires"] = {"decode2.image": (1, SIZE * 3 // 2, SIZE * 3 // 2, 3)}
SHAPES["edit"] = {"esample.latent": (1, 16, SIZE // 8, SIZE // 8), "edecode.image": (1, SIZE, SIZE, 3)}
SHAPES["edit2511"] = dict(SHAPES["edit"])
SHAPES["edit_plainneg"] = dict(SHAPES["edit"])
SHAPES["layered"] = {"lin.latent": (2, 16, 80, 80), "lsample.latent": (2, 16, 80, 80), "ldecode.image": (2, 640, 640, 3),
                     "ldecode.alpha": (2, 640, 640)}
EQUAL = [("base", "decode.image", "lora0", "decode.image"), ("lora1", "decode.image", "kohya1", "decode.image"),
         ("lora1", "decode.image", "peft1", "decode.image")]
DIFFERENT = [("base", "decode.image", "lora1", "decode.image"), ("base", "decode.image", "cfg1", "decode.image"),
             ("base", "decode.image", "fp8", "decode.image"), ("edit", "esample.latent", "edit2511", "esample.latent"),
             ("edit", "esample.latent", "edit_plainneg", "esample.latent")]
SPARSE = {"model": {"kind": "diffusion_model", "arch": NAME}, "gguf": {"kind": "diffusion_model", "arch": NAME},
          "fp8": {"kind": "diffusion_model", "arch": NAME}, "lora": {"kind": "lora"},
          "layered": {"kind": "diffusion_model", "arch": f"{NAME}.layered"}, "vae_rgba": {"kind": "vae", "arch": f"{NAME}.layered"}}

_SCALE = 0.15  # tiny linear weights: _SCALE / sqrt(fan_in) (larger random nets drift past the attention check's bf16 tolerance)
_TINY = dict(num_layers=2, attention_head_dim=128, num_attention_heads=2, joint_attention_dim=256)
_LORA = {"transformer_blocks.0.attn.to_q": (256, 256), "transformer_blocks.0.attn.add_k_proj": (256, 256),
         "transformer_blocks.1.img_mlp.net.0.proj": (1024, 256), "transformer_blocks.1.txt_mlp.net.2": (256, 1024)}


def tiny_network(layered: bool = False):
    from graft_core.families.qwen_image.network import NetConfig, QwenImageTransformer

    return QwenImageTransformer(NetConfig(**_TINY, use_additional_t_cond=layered, use_layer3d_rope=layered))


def _weights(net):
    import torch

    weights = {}
    for key, value in net.state_dict().items():
        if key.endswith(("norm_q.weight", "norm_k.weight", "norm_added_q.weight", "norm_added_k.weight", "txt_norm.weight")):
            weights[key] = 1.0 + torch.randn_like(value) * 0.1
        elif key.endswith(".bias"):
            weights[key] = torch.randn_like(value) * 0.02
        elif key.endswith("addition_t_embedding.weight"):
            weights[key] = torch.randn_like(value) * 0.1
        else:
            weights[key] = torch.randn_like(value) * (_SCALE / max(1, value.shape[-1]) ** 0.5)
    return weights


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core.components.vae import wan
    from graft_core_dev.text_check import tiny_model
    from graft_core_dev.tiny import writers

    torch.manual_seed(seed)
    net = tiny_network()
    weights = _weights(net)
    linears = [k[: -len(".weight")] for k, v in weights.items() if k.startswith("transformer_blocks.") and k.endswith(".weight") and v.ndim == 2]
    files = {
        "model": writers.write_safetensors(root / "tiny-qwen-image.safetensors", weights, dtype=torch.bfloat16),
        "fp8": writers.write_quantized(root / "tiny-qwen-image-fp8mixed.safetensors",
                                       {f"model.diffusion_model.{k}": v for k, v in weights.items()}, "fp8_scaled",
                                       layers=[f"model.diffusion_model.{k}" for k in linears[::2]]),
        "gguf": writers.write_gguf_q8_0(root / "tiny-qwen-image-Q8_0.gguf", weights, arch="qwen_image"),
    }
    enc = tiny_model("qwen2_5_vl", seed)
    te = {f"model.{k}": v.detach().clone() for k, v in enc.state_dict().items()}
    te["visual.patch_embed.proj.weight"] = torch.zeros(8, 3, 2, 14, 14, dtype=torch.bfloat16)
    files["text"] = writers.write_safetensors(root / "tiny-qwen25vl.safetensors", te)
    torch.manual_seed(seed + 2)
    vae = wan.WanVAE(wan.WanVaeConfig(16, 8, 8, (1, 2, 4, 4), 1, (False, True, True), 3, 3, 3, False, True))
    files["vae"] = writers.write_safetensors(root / "tiny-qwen-image-vae.safetensors",
                                             {k: v.detach().contiguous() for k, v in vae.state_dict().items()})
    gen = torch.Generator().manual_seed(seed + 1)
    bare, kohya, peft = {}, {}, {}
    for module, (out_dim, in_dim) in _LORA.items():
        down, up = torch.randn(4, in_dim, generator=gen) * 0.3, torch.randn(out_dim, 4, generator=gen) * 0.3
        bare.update({f"{module}.lora_down.weight": down, f"{module}.lora_up.weight": up, f"{module}.alpha": torch.tensor(4.0)})
        k = "lora_unet_" + module.replace(".", "_")
        kohya.update({f"{k}.lora_down.weight": down, f"{k}.lora_up.weight": up, f"{k}.alpha": torch.tensor(4.0)})
        peft.update({f"diffusion_model.{module}.lora_A.weight": down, f"diffusion_model.{module}.lora_B.weight": up})
    files["lora"] = writers.write_safetensors(root / "tiny-qwen-image-lora.safetensors", bare, dtype=torch.bfloat16)
    files["lora_kohya"] = writers.write_safetensors(root / "tiny-qwen-image-lora-kohya.safetensors", kohya, dtype=torch.bfloat16)
    files["lora_peft"] = writers.write_safetensors(root / "tiny-qwen-image-lora-peft.safetensors", peft, dtype=torch.bfloat16)
    # IB2: a VL text encoder with a vision tower, a Layered transformer, the Layered RGBA VAE.
    from graft_core_dev.vision_check import tiny_vl, write_vl

    vl = root / "vl"
    vl.mkdir(exist_ok=True)
    files["text_vl"] = write_vl("qwen2_5_vl", tiny_vl("qwen2_5_vl", seed + 3), vl)["vl_legacy"]
    torch.manual_seed(seed + 4)
    files["layered"] = writers.write_safetensors(root / "tiny-qwen-image-layered.safetensors", _weights(tiny_network(layered=True)),
                                                 dtype=torch.bfloat16)
    torch.manual_seed(seed + 5)
    rgba = wan.WanVAE(wan.WanVaeConfig(16, 8, 8, (1, 2, 4, 4), 1, (False, True, True), 4, 4, 3, False, True))
    files["vae_rgba"] = writers.write_safetensors(root / "tiny-qwen-image-layered-vae.safetensors",
                                                  {k: v.detach().contiguous() for k, v in rgba.state_dict().items()})
    # The edit and Layered pictures: a fixed PNG (a sampled picture would carry the attention kernels' last-bit
    # differences into the 8-bit resizes of the pictures, which the attention check compares).
    import numpy as np
    from PIL import Image

    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    noise = np.random.default_rng(seed).integers(0, 64, (SIZE, SIZE, 3))
    rgb = np.stack([xx * 4, yy * 4, (xx + yy) * 2], axis=-1) % 256
    files["picture"] = root / "picture.png"
    Image.fromarray(((rgb + noise) % 256).astype(np.uint8), "RGB").save(files["picture"])
    return files


def _file(path: Path, kind: str, arch: str = NAME) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(role: str = "model") -> list[dict]:
        return [{"id": "load", "node": "LoadQwenImageModel", "inputs": {"file": _file(files[role], "diffusion_model"), "variant": "auto",
                                                                   "weight_dtype": "auto", "memory_mode": "auto", "budget_gb": 0.0}},
                {"id": "te", "node": "LoadTextEncoder", "inputs": {"file": _file(files["text"], "text_encoder", "-"), "family": NAME,
                                                                   "weight_dtype": "auto", "device": "cpu", "vision": "off"}},
                {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae"), "family": "auto", "dtype": "fp32"}},
                {"id": "cond", "node": "TextEncodeQwenImage", "inputs": {"clip": {"$from": "te.clip"}, "text": "a red fox in snow, (sharp:1.2)"}},
                {"id": "neg", "node": "TextEncodeQwenImage", "inputs": {"clip": {"$from": "te.clip"}, "text": ""}},
                {"id": "empty", "node": "EmptyLatent", "inputs": {"arch": NAME, "preset": "custom", "width": SIZE, "height": SIZE, "batch": 1}}]

    def sample(sid: str, model: str, latent: str, *, steps: int = 3, cfg: float = 2.0, denoise: float = 1.0, seed: int = 7) -> dict:
        return {"id": sid, "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": {"$from": "cond.conditioning"},
                                                        "negative": {"$from": "neg.conditioning"}, "latent": {"$from": latent}, "seed": seed,
                                                        "steps": steps, "cfg": cfg, "sampler": "euler", "scheduler": "simple",
                                                        "denoise": denoise}}

    def decode(did: str, latent: str) -> dict:
        return {"id": did, "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": latent}, "tiled": False,
                                                          "tile_size": 512, "overlap": 64}}

    def lora(role: str, strength: float) -> list[dict]:
        return [{"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": _file(files[role], "lora"),
                                                              "strength_model": strength, "strength_clip": 0.0}},
                sample("sample", "lora.model", "empty.latent"), decode("decode", "sample.latent")]

    plain = [sample("sample", "load.model", "empty.latent"), decode("decode", "sample.latent")]

    picture = {"id": "pic", "node": "LoadImage", "inputs": {"file": {"path": str(files["picture"])}}}

    def edit(variant: str, pictures: int = 1, *, negative_pictures: bool = True) -> list[dict]:
        pics = {f"image_{i + 1}": {"$from": "pic.image"} for i in range(pictures)}
        neg = ({"id": "eneg", "node": "TextEncodeQwenImageEdit", "inputs": {"clip": {"$from": "tev.clip"}, "text": "", **pics,
                                                                             "vae": {"$from": "vae.vae"}}} if negative_pictures else
               {"id": "eneg", "node": "TextEncodeQwenImage", "inputs": {"clip": {"$from": "tev.clip"}, "text": ""}})
        return [picture, {"id": "eload", "node": "LoadQwenImageModel", "inputs": {"file": _file(files["model"], "diffusion_model"), "variant": variant,
                                                                    "weight_dtype": "auto", "memory_mode": "auto", "budget_gb": 0.0}},
                {"id": "tev", "node": "LoadTextEncoder", "inputs": {"file": _file(files["text_vl"], "text_encoder", "-"), "family": NAME,
                                                                    "weight_dtype": "auto", "device": "cpu", "vision": "auto"}},
                {"id": "epos", "node": "TextEncodeQwenImageEdit", "inputs": {"clip": {"$from": "tev.clip"}, "text": "make it blue", **pics,
                                                                             "vae": {"$from": "vae.vae"}}},
                neg,
                {"id": "esample", "node": "Sampler", "inputs": {"model": {"$from": "eload.model"}, "positive": {"$from": "epos.conditioning"},
                                                                "negative": {"$from": "eneg.conditioning"}, "latent": {"$from": "empty.latent"},
                                                                "seed": 9, "steps": 3, "cfg": 2.0, "sampler": "euler", "scheduler": "simple",
                                                                "denoise": 1.0}},
                decode("edecode", "esample.latent")]

    layered = [picture, {"id": "lload", "node": "LoadQwenImageModel", "inputs": {"file": _file(files["layered"], "diffusion_model", f"{NAME}.layered"),
                                                                    "variant": "auto", "weight_dtype": "auto", "memory_mode": "auto",
                                                                    "budget_gb": 0.0}},
               {"id": "lvae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae_rgba"], "vae", f"{NAME}.layered"), "family": "auto",
                                                            "dtype": "fp32"}},
               {"id": "lin", "node": "QwenImageLayeredInput", "inputs": {"positive": {"$from": "cond.conditioning"},
                                                                         "negative": {"$from": "neg.conditioning"}, "vae": {"$from": "lvae.vae"},
                                                                         "image": {"$from": "pic.image"}, "layers": 1, "resolution": "640"}},
               {"id": "lsample", "node": "Sampler", "inputs": {"model": {"$from": "lload.model"}, "positive": {"$from": "lin.positive"},
                                                               "negative": {"$from": "lin.negative"}, "latent": {"$from": "lin.latent"},
                                                               "seed": 11, "steps": 2, "cfg": 1.0, "sampler": "euler", "scheduler": "simple",
                                                               "denoise": 1.0}},
               # every row with alpha (QwenImageLayeredDecode gives lists, which the chain hashes cannot compare; its own run
               # is in the package's check script)
               {"id": "ldecode", "node": "VAEDecodeAlpha", "inputs": {"vae": {"$from": "lvae.vae"}, "latent": {"$from": "lsample.latent"}}}]
    second = [{"id": "enc", "node": "VAEEncode", "inputs": {"vae": {"$from": "vae.vae"}, "image": {"$from": "decode.image"}, "tiled": False,
                                                            "tile_size": 512}},
              sample("sample2", "load.model", "enc.latent", denoise=0.6, seed=8), decode("decode2", "sample2.latent")]
    hires = [{"id": "up", "node": "LatentUpscale", "inputs": {"latent": {"$from": "sample.latent"}, "method": "bicubic", "mode": "by_factor",
                                                              "factor": 1.5}},
             sample("sample2", "load.model", "up.latent", denoise=0.5, seed=8), decode("decode2", "sample2.latent")]
    return {
        "base": [*load(), *plain],
        "cfg1": [*load(), sample("sample", "load.model", "empty.latent", cfg=1.0), decode("decode", "sample.latent")],
        "lora0": [*load(), *lora("lora", 0.0)],
        "lora1": [*load(), *lora("lora", 1.0)],
        "kohya1": [*load(), *lora("lora_kohya", 1.0)],
        "peft1": [*load(), *lora("lora_peft", 1.0)],
        "fp8": [*load("fp8"), *plain],
        "gguf": [*load("gguf"), *plain],
        "img2img": [*load(), *plain, *second],
        "hires": [*load(), *plain, *hires],
        "edit": [*load(), *plain, *edit("edit_2509")],
        "edit2511": [*load(), *plain, *edit("edit_2511", 2)],
        "edit_plainneg": [*load(), *plain, *edit("edit_2509", negative_pictures=False)],
        "layered": [*load(), *plain, *layered],
    }


def dry(header: dict):
    """The network on meta, sized from the header, against the loader's key conversion (prefix and ComfyUI hints dropped)."""
    from graft_core_dev.tiny.dry import dry_load

    from graft_core.families.qwen_image.inspect import SKIPPED, detect, network_name

    info = detect(header)

    def build(shapes):
        from graft_core.families.qwen_image.network import QwenImageTransformer

        return QwenImageTransformer(info.config)

    def convert(shapes):
        return {network_name(k, info.prefix): s for k, s in shapes.items() if not k.endswith(SKIPPED)}

    return dry_load(header, build, convert)
