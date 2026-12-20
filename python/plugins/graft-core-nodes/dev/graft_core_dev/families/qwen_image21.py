"""Harness file of the Qwen-Image 2.1 family (families/qwen_image21): tiny transformer (single-file names, bf16, ConvRot
int8 and GGUF Q8_0 copies), a tiny Qwen3-VL text encoder, a tiny Qwen-Image 2.1 VAE, a LoRA with the published Turbo
LoRA's key layout (diffusion_model. prefix, lora_down / lora_up / alpha, a .diff on a norm), a kohya LoRA with a
different rank per module (lora_unet_ underscored names), a PEFT step LoRA (Pruna's layout: lora_A / lora_B on the split
SwiGLU gate_layer / proj), a tiny Qwen3-VL with its vision tower, and the chains: Turbo text to image, base with CFG,
LoRA 0 / 1, kohya LoRA 0 / 1, the 8-step schedule with and without the step LoRA, the quantised copies, KV cache off,
image to image, a hires pass, and edits with three condition images (one with alpha; KV cache on / off; CFG with a
text-only negative, which runs each entry on its own).
"""

from __future__ import annotations

import os
from pathlib import Path

NAME = "qwen_image21"
PLUGIN = "python/plugins/graft-core-nodes"
EXAMPLES = ["examples/qwen-image-21-turbo.graft", "examples/qwen-image-21-edit.graft"]
DRY = ("model", "int8")
MODEL_FOLDER = "qwen_image21"
SIZE = 64  # pixels: a 4 x 4 token latent

_IMAGE = {"decode.image": (1, SIZE, SIZE, 3)}
SHAPES = {name: _IMAGE for name in ("turbo", "base_cfg", "lora0", "lora1", "int8", "gguf", "nocache")}
SHAPES["img2img"] = {"decode2.image": (1, SIZE, SIZE, 3)}
SHAPES["hires"] = {"decode2.image": (1, SIZE * 3 // 2, SIZE * 3 // 2, 3)}
SHAPES.update({name: _IMAGE for name in ("kohya0", "kohya1", "step8", "step8_lora")})
EDIT = 256  # pixels: the edit node's smallest resolution (the Qwen3-VL processor's minimum area is 256 x 256)
SHAPES.update({name: {"edecode.image": (1, EDIT, EDIT, 3)} for name in ("edit", "edit_nocache", "edit_cfg")})
EQUAL = [("turbo", "decode.image", "lora0", "decode.image"), ("turbo", "decode.image", "kohya0", "decode.image"),
         ("edit", "edecode.image", "edit_nocache", "edecode.image")]
DIFFERENT = [("turbo", "decode.image", "lora1", "decode.image"), ("turbo", "decode.image", "base_cfg", "decode.image"),
             ("turbo", "decode.image", "int8", "decode.image"), ("turbo", "decode.image", "kohya1", "decode.image"),
             ("step8", "decode.image", "step8_lora", "decode.image"), ("edit", "edecode.image", "edit_cfg", "edecode.image")]
SPARSE = {"lora": {"kind": "lora"}}

_TINY = dict(layers=2, inner=256, head_dim=128, context_in=64, mlp_hidden=768)


def tiny_network():
    from graft_core.families.qwen_image21.network import NetConfig, QwenImage21Transformer

    return QwenImage21Transformer(NetConfig(**_TINY))


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core.components.vae import wan
    from graft_core_dev.text_check import tiny_model
    from graft_core_dev.tiny import writers

    torch.manual_seed(seed)
    net = tiny_network()
    weights = {}
    for key, value in net.state_dict().items():
        if key.endswith(("norm_q.weight", "norm_k.weight")):
            weights[key] = 1.0 + torch.randn_like(value) * 0.1
        elif key.endswith("text_norm.weight"):  # zero-centred: the scale is weight + 1
            weights[key] = torch.randn_like(value) * 0.1
        else:
            weights[key] = torch.randn_like(value) * (0.6 / max(1, value.shape[-1]) ** 0.5)
    files = {
        "model": writers.write_safetensors(root / "tiny-qwen-image-21-turbo.safetensors", weights, dtype=torch.bfloat16),
        "int8": writers.write_quantized(root / "tiny-qwen-image-21-turbo-int8.safetensors", weights, "int8", convrot=256,
                                        layers=[k[: -len(".weight")] for k in weights if k.startswith("transformer_blocks.")
                                                and k.endswith(".weight") and weights[k].ndim == 2]),
        "gguf": writers.write_gguf_q8_0(root / "tiny-qwen-image-21-turbo-Q8_0.gguf",
                                        {f"model.diffusion_model.{k}": v for k, v in weights.items()}, arch="qwen_image"),
    }
    enc = tiny_model("qwen3_vl", seed)
    te = {f"model.language_model.{k}": v.detach().clone() for k, v in enc.state_dict().items()}
    te["model.visual.patch_embed.proj.weight"] = torch.zeros(8, 3, 2, 16, 16, dtype=torch.bfloat16)
    files["text"] = writers.write_safetensors(root / "tiny-qwen3vl.safetensors", te)
    torch.manual_seed(seed + 2)
    vae = wan.WanVAE(wan.WanVaeConfig(64, 8, 12, (1, 2, 4, 8, 8), 2, (False, True, True, True), 4, 4, 1, True, True))
    files["vae"] = writers.write_safetensors(root / "tiny-qwen-image-21-vae.safetensors",
                                             {k: v.detach().contiguous() for k, v in vae.state_dict().items()})
    gen = torch.Generator().manual_seed(seed + 1)
    lora = {}
    for module, (out_dim, in_dim) in {"transformer_blocks.0.attn.to_q": (256, 256), "transformer_blocks.1.img_mlp.gate_up": (1536, 256),
                                      "txt_in.in_layer": (256, 64)}.items():
        lora[f"diffusion_model.{module}.lora_down.weight"] = torch.randn(4, in_dim, generator=gen) * 0.3
        lora[f"diffusion_model.{module}.lora_up.weight"] = torch.randn(out_dim, 4, generator=gen) * 0.3
        lora[f"diffusion_model.{module}.alpha"] = torch.tensor(4.0)
    lora["diffusion_model.transformer_blocks.0.attn.norm_q.diff"] = torch.randn(128, generator=gen) * 0.1
    files["lora"] = writers.write_safetensors(root / "tiny-qwen-image-21-lora.safetensors", lora, dtype=torch.bfloat16)
    kohya = {}  # dynamic rank: every module its own rank
    for (module, (out_dim, in_dim)), rank in zip({"transformer_blocks_0_attn_to_q": (256, 256), "transformer_blocks_0_img_mlp_gate_up": (1536, 256),
                                                  "transformer_blocks_1_img_mlp_out": (256, 768), "img_in": (256, 64)}.items(), (2, 6, 3, 5)):
        kohya[f"lora_unet_{module}.lora_down.weight"] = torch.randn(rank, in_dim, generator=gen) * 0.3
        kohya[f"lora_unet_{module}.lora_up.weight"] = torch.randn(out_dim, rank, generator=gen) * 0.3
        kohya[f"lora_unet_{module}.alpha"] = torch.tensor(float(rank) / 2)
    files["kohya"] = writers.write_safetensors(root / "tiny-qwen-image-21-kohya.safetensors", kohya, dtype=torch.bfloat16)
    peft = {}  # Pruna's step LoRA layout: diffusers names, the SwiGLU split into gate_layer / proj
    for module, (out_dim, in_dim) in {"transformer_blocks.0.attn.to_k": (256, 256), "transformer_blocks.0.img_mlp.gate_layer": (768, 256),
                                      "transformer_blocks.0.img_mlp.proj": (768, 256), "transformer_blocks.1.img_mlp.out": (256, 768)}.items():
        peft[f"transformer.{module}.lora_A.weight"] = torch.randn(4, in_dim, generator=gen) * 0.3
        peft[f"transformer.{module}.lora_B.weight"] = torch.randn(out_dim, 4, generator=gen) * 0.3
    files["peft"] = writers.write_safetensors(root / "tiny-qwen-image-21-step-lora.safetensors", peft, dtype=torch.bfloat16)
    from graft_core_dev.vision_check import tiny_vl, write_vl

    files["text_vl"] = write_vl("qwen3_vl", tiny_vl("qwen3_vl", seed), root)["vl"]
    # graft validate needs an installed Qwen3-VL-8B encoder (the header rules know the real sizes only): a sparse file from a
    # captured header, when one is there (`$GRAFT_SCRATCH_DIR/headers/qwen3vl_8b/*.header.json`).
    captured = sorted((Path(os.environ.get("GRAFT_SCRATCH_DIR", "")) / "headers" / "qwen3vl_8b").glob("*.header.json"))
    if captured:
        from graft_core_dev.tiny.sparse import sparse_file

        files["text_header"] = sparse_file(captured[0], root / "qwen3vl-8b-sparse.safetensors")
    return files


def _file(path: Path, kind: str, arch: str = NAME) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(role: str = "model", variant: str = "turbo", kv: bool = True, te: str = "text") -> list[dict]:
        return [{"id": "load", "node": "LoadQwenImage21Model", "inputs": {"file": _file(files[role], "diffusion_model"), "variant": variant,
                                                                     "weight_dtype": "auto", "kv_cache": kv, "memory_mode": "auto"}},
                {"id": "te", "node": "LoadTextEncoder", "inputs": {"file": _file(files[te], "text_encoder", "-"), "family": NAME,
                                                                   "weight_dtype": "auto", "device": "cpu",
                                                                   "vision": "off" if te == "text" else "auto"}},
                {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae"), "family": "auto", "dtype": "fp32"}},
                {"id": "cond", "node": "TextEncodeQwenImage21", "inputs": {"clip": {"$from": "te.clip"}, "text": "a red fox in snow"}},
                {"id": "neg", "node": "TextEncodeQwenImage21", "inputs": {"clip": {"$from": "te.clip"}, "text": ""}},
                {"id": "empty", "node": "EmptyLatent", "inputs": {"arch": NAME, "preset": "custom", "width": SIZE, "height": SIZE, "batch": 1}}]

    def sample(sid: str, model: str, latent: str, *, steps: int = 3, cfg: float = 1.0, denoise: float = 1.0, seed: int = 7,
               pos: str = "cond", neg: str = "neg") -> dict:
        return {"id": sid, "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": {"$from": f"{pos}.conditioning"},
                                                        "negative": {"$from": f"{neg}.conditioning"}, "latent": {"$from": latent}, "seed": seed,
                                                        "steps": steps, "cfg": cfg, "sampler": "euler", "scheduler": "simple",
                                                        "denoise": denoise}}

    def decode(did: str, latent: str) -> dict:
        return {"id": did, "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": latent}, "tiled": False,
                                                          "tile_size": 512, "overlap": 64}}

    def lora(strength: float, role: str = "lora") -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": _file(files[role], "lora"),
                                                             "strength_model": strength, "strength_clip": 0.0}}

    def edit(eid: str, text: str) -> dict:
        pics = {f"image_{k}": {"$from": "decode.image"} for k in (1, 2, 3)}
        return {"id": eid, "node": "TextEncodeQwenImage21Edit", "inputs": {"clip": {"$from": "te.clip"}, "vae": {"$from": "vae.vae"},
                                                                          "text": text, **pics, "alpha_2": {"$from": "alpha.alpha"},
                                                                          "resolution": EDIT}}

    def edits(kv: bool = True, cfg: float = 1.0, neg: str = "eneg") -> list[dict]:
        return [*load(kv=kv, te="text_vl"), *plain,
                {"id": "alpha", "node": "VAEDecodeAlpha", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": "sample.latent"}}},
                edit("epos", "put the fox from image 1 next to the one in image 3"), edit("eneg", ""),
                sample("esample", "load.model", "epos.latent", cfg=cfg, pos="epos", neg=neg, seed=9), decode("edecode", "esample.latent")]

    plain = [sample("sample", "load.model", "empty.latent"), decode("decode", "sample.latent")]
    second = [{"id": "enc", "node": "VAEEncode", "inputs": {"vae": {"$from": "vae.vae"}, "image": {"$from": "decode.image"}, "tiled": False,
                                                            "tile_size": 512}},
              sample("sample2", "load.model", "enc.latent", denoise=0.6, seed=8), decode("decode2", "sample2.latent")]
    hires = [{"id": "up", "node": "LatentUpscale", "inputs": {"latent": {"$from": "sample.latent"}, "method": "bicubic", "mode": "by_factor",
                                                              "factor": 1.5}},
             sample("sample2", "load.model", "up.latent", denoise=0.5, seed=8), decode("decode2", "sample2.latent")]
    return {
        "turbo": [*load(), *plain],
        "base_cfg": [*load(variant="base"), sample("sample", "load.model", "empty.latent", steps=3, cfg=2.5), decode("decode", "sample.latent")],
        "lora0": [*load(), lora(0.0), sample("sample", "lora.model", "empty.latent"), decode("decode", "sample.latent")],
        "lora1": [*load(), lora(1.0), sample("sample", "lora.model", "empty.latent"), decode("decode", "sample.latent")],
        "kohya0": [*load(), lora(0.0, "kohya"), sample("sample", "lora.model", "empty.latent"), decode("decode", "sample.latent")],
        "kohya1": [*load(), lora(1.0, "kohya"), sample("sample", "lora.model", "empty.latent"), decode("decode", "sample.latent")],
        "step8": [*load(variant="8step"), sample("sample", "load.model", "empty.latent", steps=8), decode("decode", "sample.latent")],
        "step8_lora": [*load(variant="8step"), lora(1.0, "peft"), sample("sample", "lora.model", "empty.latent", steps=8),
                       decode("decode", "sample.latent")],
        "edit": edits(),
        "edit_nocache": edits(kv=False),
        "edit_cfg": edits(cfg=2.5, neg="neg"),
        "int8": [*load("int8"), *plain],
        "gguf": [*load("gguf"), *plain],
        "nocache": [*load(kv=False), *plain],
        "img2img": [*load(), *plain, *second],
        "hires": [*load(), *plain, *hires],
    }


def kv_cache_proof(path: str, size: int = 1024, device: str = "cuda") -> int:
    """Real-weight check (batch runner, under the GPU lock): one forward that fills the KV cache at t = 0.9, then the same
    second-step input at t = 0.5 with the cache and without it; prints the max difference relative to the output's
    range and returns 0 when it is within 1e-3. Random text states stand in for an encoded prompt (the cache does not
    depend on what the text says).

        python -c "from graft_core_dev.families import qwen_image21 as q; raise SystemExit(q.kv_cache_proof('<transformer file>'))"
    """
    import time

    import torch

    from graft_core.families.qwen_image21.loaders import build
    from graft_core.families.qwen_image21.network import KVCache

    t0 = time.time()
    model = build(path, compute_dtype=torch.float32).to(device)  # fp32 activations: the comparison is not bf16 rounding
    print(f"loaded in {time.time() - t0:.1f} s")
    gen = torch.Generator().manual_seed(0)
    h = w = size // 16
    x1, x2 = (torch.randn(1, h * w, 64, generator=gen).to(device) for _ in range(2))
    ctx = (torch.randn(1, 96, model.cfg.context_in, generator=gen) * 0.5).to(device)
    shapes = [(1, h, w)]
    with torch.inference_mode():
        cache = KVCache(len(model.transformer_blocks))
        model(x1, ctx, torch.tensor([0.9], device=device), shapes, cache=cache)
        t1 = time.time()
        cached = model(x2, ctx, torch.tensor([0.5], device=device), shapes, cache=cache).float()
        t2 = time.time()
        full = model(x2, ctx, torch.tensor([0.5], device=device), shapes).float()
        t3 = time.time()
    rel = float((cached - full).abs().max() / full.abs().max().clamp_min(1e-6))
    print(f"cached step {t2 - t1:.3f} s, full step {t3 - t2:.3f} s, max |cached - full| / max |full| = {rel:.2e}, "
          f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if device == "cuda" else f"rel {rel:.2e}")
    print("KV cache proof:", "OK" if rel <= 1e-3 else "FAIL")
    return 0 if rel <= 1e-3 else 1


def dry(header: dict):
    """The network on meta, sized from the header, against the loader's key conversion."""
    from graft_core_dev.tiny.dry import dry_load

    from graft_core.families.qwen_image21.inspect import SKIPPED, detect, network_name

    info = detect(header)

    def build(shapes):
        from graft_core.families.qwen_image21.network import QwenImage21Transformer

        return QwenImage21Transformer(info.config)

    def convert(shapes):
        out = {network_name(k, info.prefix): s for k, s in shapes.items() if not k.endswith(SKIPPED)}
        if info.layout == "diffusers":
            for key in [k for k in out if k.endswith(".img_mlp.gate_layer.weight")]:
                gate, up = out.pop(key), out.pop(key.replace(".gate_layer.", ".proj."))
                out[key.replace(".gate_layer.", ".gate_up.")] = (gate[0] + up[0], *gate[1:])
        return out

    return dry_load(header, build, convert)
