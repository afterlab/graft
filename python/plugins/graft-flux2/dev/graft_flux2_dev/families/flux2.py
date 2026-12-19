"""Harness file of the FLUX.2 family (graft.flux2): tiny transformer, text encoder and VAE, chains, captured-header dry loads.

The tiny transformer has the BFL key names and layout of klein 4B with its widths scaled down (3072 -> 128, one head of 128,
one double and one single block) and random seeded weights; fp8 and GGUF Q8_0 copies of it; a kohya and a ComfyUI-named LoRA on it; a 28-layer
Qwen3 text encoder 64 wide (the recipe taps layers 9, 18 and 27, so the tiny transformer takes 192-wide text); a
diffusers-layout FLUX.2 VAE with 32-channel blocks. The chains run on the core pack and this pack together (both
plugins loaded in one host, as the shared worker loads them); the worker-process chain uses only this pack's nodes.
The captured klein 4B header (`$GRAFT_SCRATCH_DIR/headers/flux2/*.header.json`), when one is there, becomes a sparse file the registry scan must call `diffusion_model / flux2.klein4b`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

NAME = "flux2"
PLUGIN = "python/plugins/graft-flux2"
EXAMPLES = ["examples/flux2-klein-4b.graft", "examples/flux2-klein-edit.graft", "examples/flux2-klein-9b-gguf.graft"]
DRY = ("model", "gguf")
MODEL_FOLDER = "flux2"
SIZE = 64

_DECODE = {"decode.image": (1, SIZE, SIZE, 3)}
SHAPES = {"loader": {"empty.latent": (1, 128, SIZE // 16, SIZE // 16)}, **{n: _DECODE for n in ("base", "cfg", "fp8", "gguf", "dev", "dev_g2", "lora0",
                                                                                                  "lora1", "comfy_lora", "edit", "img2img")}}
EQUAL = [("base", "decode.image", "lora0", "decode.image")]
DIFFERENT = [("base", "decode.image", "lora1", "decode.image"), ("base", "decode.image", "comfy_lora", "decode.image"),
             ("base", "decode.image", "edit", "decode.image"), ("base", "decode.image", "cfg", "decode.image"),
             ("dev", "decode.image", "dev_g2", "decode.image")]
SPARSE = {"klein4b_header": {"kind": "diffusion_model", "arch": "flux2.klein4b"}, "vae": {"kind": "vae", "arch": "flux2"}}

_SHAPES = {  # klein 4B with one double and one single block and its widths scaled down (3072 -> 128), in the order of the real file
    "double_blocks.0.img_attn.norm.key_norm.scale": (128,),
    "double_blocks.0.img_attn.norm.query_norm.scale": (128,),
    "double_blocks.0.img_attn.proj.weight": (128, 128),
    "double_blocks.0.img_attn.qkv.weight": (384, 128),
    "double_blocks.0.img_mlp.0.weight": (768, 128),
    "double_blocks.0.img_mlp.2.weight": (128, 384),
    "double_blocks.0.txt_attn.norm.key_norm.scale": (128,),
    "double_blocks.0.txt_attn.norm.query_norm.scale": (128,),
    "double_blocks.0.txt_attn.proj.weight": (128, 128),
    "double_blocks.0.txt_attn.qkv.weight": (384, 128),
    "double_blocks.0.txt_mlp.0.weight": (768, 128),
    "double_blocks.0.txt_mlp.2.weight": (128, 384),
    "double_stream_modulation_img.lin.weight": (768, 128),
    "double_stream_modulation_txt.lin.weight": (768, 128),
    "final_layer.adaLN_modulation.1.weight": (256, 128),
    "final_layer.linear.weight": (128, 128),
    "img_in.weight": (128, 128),
    "single_blocks.0.linear1.weight": (1152, 128),
    "single_blocks.0.linear2.weight": (128, 512),
    "single_blocks.0.norm.key_norm.scale": (128,),
    "single_blocks.0.norm.query_norm.scale": (128,),
    "single_stream_modulation.lin.weight": (384, 128),
    "time_in.in_layer.weight": (128, 256),
    "time_in.out_layer.weight": (128, 128),
    "txt_in.weight": (128, 192),
}
TE_LAYERS = 28


def tiny_shapes() -> dict[str, tuple[int, ...]]:
    return dict(_SHAPES)


def _tiny_te(seed: int):
    import torch
    import transformers

    from graft_core_dev.text_check import tiny_config

    cfg = tiny_config("qwen3")
    cfg.num_hidden_layers = TE_LAYERS
    cfg.layer_types = ["full_attention"] * TE_LAYERS
    torch.manual_seed(seed)
    model = transformers.Qwen3Model(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.normal_(1.0, 0.1) if name.endswith("norm.weight") else p.normal_(0.0, 0.08)
    return model.to(torch.bfloat16).eval()


def _tiny_vae(seed: int):
    import torch
    from diffusers import AutoencoderKLFlux2

    from graft_core.components.vae.flux2 import config_for

    found = {"encoder_channels": [32, 32, 32, 32], "decoder_channels": [32, 32, 32, 32], "layers_per_block": 1, "post_quant": True}
    torch.manual_seed(seed)
    vae = AutoencoderKLFlux2.from_config(config_for(found))
    with torch.no_grad():
        vae.bn.running_mean.normal_(0.0, 0.1)
        vae.bn.running_var.uniform_(0.5, 1.5)
    return vae.eval()


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.tiny import sparse, writers

    root.mkdir(parents=True, exist_ok=True)
    weights = writers.seeded(tiny_shapes(), seed, scale=0.05)
    for key in weights:
        if key.endswith("_norm.scale"):
            weights[key] = 1.0 + 0.1 * weights[key]
    # A small output projection keeps the prediction small, so the cross-family attention check's tolerance (2e-3) sees
    # kernel differences rather than one bf16 rounding step of an order-one velocity.
    weights["final_layer.linear.weight"] = weights["final_layer.linear.weight"] * 0.05
    # A dev-style file: the klein tensors plus the guidance embedder (same shapes as the time embedder).
    dev_weights = dict(weights)
    dev_weights["guidance_in.in_layer.weight"] = weights["time_in.in_layer.weight"] * 1.0
    dev_weights["guidance_in.out_layer.weight"] = weights["time_in.out_layer.weight"] * 1.0
    dev_weights["guidance_in.in_layer.bias"] = weights["time_in.in_layer.bias"] * 1.0 if "time_in.in_layer.bias" in weights else None
    dev_weights = {k: v for k, v in dev_weights.items() if v is not None}
    te = _tiny_te(seed + 2)
    vae = _tiny_vae(seed + 3)
    lora_targets = {"double_blocks_0_img_attn_qkv": (384, 128), "double_blocks_0_txt_mlp_0": (768, 128),
                    "single_blocks_0_linear1": (1152, 128)}
    comfy_targets = {"double_blocks.0.img_attn.proj": (128, 128), "single_blocks.0.linear2": (128, 512)}
    files = {
        "model": writers.write_safetensors(root / "tiny-flux2-klein.safetensors", weights, dtype=torch.bfloat16),
        "dev": writers.write_safetensors(root / "tiny-flux2-dev.safetensors", dev_weights, dtype=torch.bfloat16),
        "fp8": writers.write_fp8(root / "tiny-flux2-klein-fp8.safetensors", weights),
        "gguf": writers.write_gguf_q8_0(root / "tiny-flux2-klein-Q8_0.gguf", weights, arch="flux"),
        "lora": writers.write_kohya_lora(root / "tiny-flux2-lora.safetensors", lora_targets, prefix="lora_unet_", seed=seed + 4),
        "comfy_lora": writers.write_peft_lora(root / "tiny-flux2-comfy-lora.safetensors", comfy_targets, prefix="diffusion_model.",
                                              seed=seed + 5),
        "te": writers.write_safetensors(root / "tiny-qwen3-28l.safetensors", {f"model.{k}": v for k, v in te.state_dict().items()}),
        "vae": writers.write_safetensors(root / "tiny-flux2-vae.safetensors", {k: v for k, v in vae.state_dict().items()
                                                                                if not k.endswith("num_batches_tracked")}),
    }
    captured = sorted((Path(os.environ.get("GRAFT_SCRATCH_DIR", "")) / "headers" / NAME).glob("*klein-4b*.header.json"))
    if captured:
        files["klein4b_header"] = sparse.sparse_file(captured[0], root / "flux-2-klein-4b.safetensors")
    return files


def _file(path: Path, kind: str, arch: str | None = None) -> dict:
    out = {"path": str(path), "name": path.name, "kind": kind}
    return {**out, "arch": arch} if arch else out


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(role: str = "model") -> dict:
        return {"id": "load", "node": "LoadFlux2Model", "inputs": {"file": _file(files[role], "diffusion_model"), "weight_dtype": "auto",
                                                                   "memory_mode": "auto"}}

    te = {"id": "te", "node": "LoadTextEncoder", "inputs": {"file": _file(files["te"], "text_encoder"), "family": "flux2"}}
    vae = {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae", "flux2"), "dtype": "fp32"}}
    empty = {"id": "empty", "node": "EmptyFlux2Latent", "inputs": {"width": SIZE, "height": SIZE, "batch": 1}}

    def lora(strength: float, role: str = "lora") -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": _file(files[role], "lora"),
                                                             "strength_model": strength, "strength_clip": 0.0}}

    def rest(model: str, *, cfg: float = 1.0, cond: str = "cond.conditioning", latent: str = "empty.latent", denoise: float = 1.0,
             sid: str = "sample", did: str = "decode") -> list[dict]:
        return [
            {"id": sid, "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": {"$from": cond}, "negative": {"$from": "neg.conditioning"},
                                                      "latent": {"$from": latent}, "seed": 7, "steps": 2, "cfg": cfg, "sampler": "euler",
                                                      "scheduler": "simple", "denoise": denoise}},
            {"id": did, "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": f"{sid}.latent"}, "tiled": False}},
        ]

    prompt = [te, {"id": "cond", "node": "TextEncodeFlux2", "inputs": {"clip": {"$from": "te.clip"}, "text": "a red fox in (snow:1.2)"}},
              {"id": "neg", "node": "TextEncodeFlux2", "inputs": {"clip": {"$from": "te.clip"}, "text": ""}}, vae, empty]
    encode = {"id": "enc", "node": "VAEEncode", "inputs": {"vae": {"$from": "vae.vae"}, "image": {"$from": "decode0.image"}, "tiled": False}}
    refs = [{"id": "ref1", "node": "ReferenceLatent", "inputs": {"conditioning": {"$from": "cond.conditioning"}, "latent": {"$from": "enc.latent"}}},
            {"id": "ref2", "node": "ReferenceLatent", "inputs": {"conditioning": {"$from": "ref1.conditioning"}, "latent": {"$from": "enc.latent"}}}]
    first = rest("load.model", sid="sample0", did="decode0")

    def guide(value: float) -> dict:
        return {"id": "guide", "node": "Flux2Guidance", "inputs": {"conditioning": {"$from": "cond.conditioning"}, "guidance": value}}

    return {
        "loader": [load(), empty],
        "base": [load(), *prompt, *rest("load.model")],
        "cfg": [load(), *prompt, *rest("load.model", cfg=3.0)],
        "fp8": [load("fp8"), *prompt, *rest("load.model")],
        "dev": [load("dev"), *prompt, guide(2.0), *rest("load.model", cond="guide.conditioning")],
        "dev_g2": [load("dev"), *prompt, guide(7.0), *rest("load.model", cond="guide.conditioning")],
        "gguf": [load("gguf"), *prompt, *rest("load.model")],
        "lora0": [load(), lora(0.0), *prompt, *rest("lora.model")],
        "lora1": [load(), lora(1.0), *prompt, *rest("lora.model")],
        "comfy_lora": [load(), lora(1.0, "comfy_lora"), *prompt, *rest("lora.model")],
        "edit": [load(), *prompt, *first, encode, *refs, *rest("load.model", cond="ref2.conditioning")],
        "img2img": [load(), *prompt, *first, encode, *rest("load.model", latent="enc.latent", denoise=0.5)],
    }


def dry(header: dict):
    """The FLUX.2 transformer on meta, config from the header's shapes, against the converter's names."""
    from graft_core_dev.tiny.dry import dry_load

    from graft_flux2.network import PREFIXES, Flux2Network, config_from_shapes, convert

    def strip(shapes):
        out = {}
        for k, v in shapes.items():
            for p in PREFIXES:
                if k.startswith(p):
                    k = k[len(p):]
                    break
            out[k] = tuple(v)
        return out

    def build(shapes):
        return Flux2Network.from_config(config_from_shapes(strip(shapes)))

    def names(shapes):
        import torch

        probes = {k: torch.empty(v, device="meta") for k, v in strip(shapes).items()}
        return {k: tuple(v.shape) for k, v in convert(probes).items()}

    return dry_load(header, build, names)


def _host_for(plugin_dir: Path):
    """Both packs in one host (the FLUX.2 nodes run on the core pack's shared nodes)."""
    from graft_worker import _protocol as p

    from graft_core_dev.tools.node_harness import NodeHost

    repo = Path(__file__).resolve().parents[6]
    host = NodeHost(repo / "python/plugins/graft-core-nodes")
    root = Path(plugin_dir).resolve()
    manifest = json.loads((root / "graft-plugin.json").read_text(encoding="utf-8"))
    host.plugins.load(p.PluginLoad(name=manifest["name"], version=manifest["version"], root=str(root), manifest_hash=manifest["manifest_hash"]))
    host.nodes = {n.spec["id"]: n for n in host.plugins.by_entry.values()}
    return host


def _install_host() -> None:
    from graft_core_dev.tiny import chain

    chain.host_for = _host_for


_install_host()
