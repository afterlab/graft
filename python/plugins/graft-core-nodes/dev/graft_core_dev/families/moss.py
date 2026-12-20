"""Harness file of the MOSS-Image family (families/moss): a tiny DiT in the Comfy-Org layout (fused `proj.qkv`, bf16), the
same weights under the vendor's split q/k/v names and as int8, a tiny Qwen3.5 encoder (text_check's), a tiny FLUX.2 VAE, a
PEFT LoRA on split q/k/v names, a kohya LoRA on the fused names, an edit LoRA in the MOSS edit layout (bare `lora_A` /
`lora_B`, `adapter_config` metadata), and the chains (text to image, CFG with and without the unconditional skip,
LoRA strength 0 / 1, edit with two references, img2img). Captured headers (`$GRAFT_SCRATCH_DIR/headers/moss/*.header.json`:
SFT bf16 and int8 / ConvRot, Base int8 / ConvRot, Kromoss int8 / ConvRot) are dry-loaded.

The tiny files keep every real key name and the 128-channel latent; widths shrink (DiT 64 wide, 2 heads, 3 blocks; the
text refiner takes the tiny encoder's 64-wide states).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

NAME = "moss"
PLUGIN = "python/plugins/graft-core-nodes"
# The image-to-image and edit templates need a picture, so they are not validated here. graft validate needs the FLUX.2 VAE
# rule of the graft-flux2 pack, which check_family does not load: the examples' VAE slot then reads "missing" here.
EXAMPLES = ["examples/moss.graft", "examples/moss-edit.graft", "assets/templates/moss-text-to-image.graft",
            "assets/templates/moss-hires-fix.graft", "assets/templates/moss-layout.graft", "assets/templates/kromoss-dmd-8-steps.graft"]
DRY = ("model", "split", "int8")
MODEL_FOLDER = "moss"
SIZE = 64
SKIP = 1  # the tiny DiT's unconditional skip block (the release's 22 is past its 3 blocks)

_CHAINS = ("base", "split", "int8", "noskip", "lora0", "lora1", "kohya1", "edit0", "edit", "img2img")
SHAPES = {name: {"decode.image": (1, SIZE, SIZE, 3)} for name in _CHAINS}
EQUAL = [("base", "decode.image", "split", "decode.image"), ("base", "decode.image", "lora0", "decode.image")]
DIFFERENT = [("base", "decode.image", "noskip", "decode.image"), ("base", "decode.image", "lora1", "decode.image"),
             ("base", "decode.image", "kohya1", "decode.image"), ("base", "decode.image", "int8", "decode.image"),
             ("edit0", "decode.image", "edit", "decode.image"), ("base", "pos.conditioning", "base", "neg.conditioning")]
SPARSE = {"model": {"kind": "diffusion_model", "arch": "moss"}, "split": {"kind": "diffusion_model", "arch": "moss"},
          "lora": {"kind": "lora", "arch": "moss"}, "kohya": {"kind": "lora", "arch": "moss"}, "edit_lora": {"kind": "lora", "arch": "moss"}}
PROMPT = 'A red fox reading a newspaper titled "MOSS" on a park bench, golden hour'


def tiny_config():
    from graft_core.families.moss.network import MossConfig

    return MossConfig(dim=64, ffn=96, heads=2, layers=3, text_dim=64, text_blocks=2)


def tiny_dit_state(seed: int) -> dict:
    import torch

    from graft_core.families.moss.network import MossDiT

    torch.manual_seed(seed)
    model = MossDiT(tiny_config())
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm1.weight") or name.endswith("norm2.weight") or name.endswith("_norm.weight") or "final_norm" in name:
                p.normal_(1.0, 0.1)
            else:
                p.normal_(0.0, 0.08)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    state["rope.bands"] = torch.zeros(4)  # the release keeps the (derived) frequency table; the loader ignores it
    return state


def split_names(state: dict) -> dict:
    out = {}
    for key, value in state.items():
        if key.endswith(".proj.qkv.weight"):
            base = key[: -len(".qkv.weight")]
            for part, rows in zip("qkv", value.chunk(3, 0)):
                out[f"{base}.{part}.weight"] = rows.clone()
        else:
            out[key] = value
    return out


def tiny_vae(seed: int):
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

    from graft_core_dev.text_check import tiny_model, write_layouts
    from graft_core_dev.tiny import writers

    root.mkdir(parents=True, exist_ok=True)
    dit = tiny_dit_state(seed)
    blocks = {k[: -len(".weight")] for k in dit if k.startswith("layers.") and k.endswith(".weight") and dit[k].ndim == 2}
    split_targets = {"layers.0.proj.q": (64, 64), "layers.1.proj.v": (64, 64), "layers.2.proj.ffn_up_gate": (192, 64),
                     "text_embedder.blocks.0.qkv": (192, 64)}
    files = {
        "model": writers.write_safetensors(root / "tiny-moss.safetensors", dit, dtype=torch.bfloat16),
        "split": writers.write_safetensors(root / "tiny-moss-vendor.safetensors", split_names(dit), dtype=torch.bfloat16),
        "int8": writers.write_quantized(root / "tiny-moss-int8.safetensors", dit, "int8", layers=sorted(blocks)),
        "lora": writers.write_peft_lora(root / "tiny-moss-lora.safetensors", split_targets, prefix="diffusion_model.", rank=4, seed=seed + 3),
        "kohya": writers.write_kohya_lora(root / "tiny-moss-kohya.safetensors", {"layers.1.proj.qkv": (192, 64), "layers.0.proj.o": (64, 64)},
                                          rank=4, seed=seed + 4),
        "vae": writers.write_safetensors(root / "tiny-flux2-vae.safetensors", {k: v for k, v in tiny_vae(seed + 5).state_dict().items()
                                                                                if not k.endswith("num_batches_tracked")}),
    }
    gen = torch.Generator().manual_seed(seed + 6)
    edit = {}
    for i in range(3):
        for part, (out_f, in_f) in {"q": (64, 64), "k": (64, 64), "v": (64, 64), "o": (64, 64), "ffn_up_gate": (192, 64),
                                    "ffn_down": (64, 96)}.items():
            edit[f"layers.{i}.proj.{part}.lora_A"] = torch.randn(4, in_f, generator=gen) * 0.1
            edit[f"layers.{i}.proj.{part}.lora_B"] = torch.randn(out_f, 4, generator=gen) * 0.1
    config = {"format": "moss-edit-lora", "format_version": 1,
              "metadata": {"edit_contract": "ref-prefix-only-t0__target-text-original-moss-v1"}}
    files["edit_lora"] = writers.write_safetensors(root / "tiny-moss-edit-lora.safetensors", edit, dtype=torch.bfloat16,
                                                   metadata={"adapter_config": json.dumps(config)})
    te = write_layouts("qwen3_5", tiny_model("qwen3_5", seed), root / "te")
    files["te"] = te["hf"]
    # graft validate resolves the examples' Qwen3.5-9B and FLUX.2 VAE slots to sparse files of the real headers, when captured
    from graft_core_dev.tiny.sparse import sparse_file

    scratch = Path(os.environ.get("GRAFT_SCRATCH_DIR", "")) / "headers"
    for role, folder in (("te_header", "moss-te"), ("vae_header", "moss-vae")):
        captured = sorted((scratch / folder).glob("*.header.json"))
        if captured:
            files[role] = sparse_file(captured[0], root / "headers" / captured[0].name.removesuffix(".header.json"))
    return files


def _file(path: Path, kind: str, arch: str | None = "moss") -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, **({"arch": arch} if arch else {})}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(role: str = "model", skip: int = SKIP) -> list[dict]:
        return [
            {"id": "load", "node": "LoadMossModel", "inputs": {"file": _file(files[role], "diffusion_model"), "uncond_skip_layer": skip,
                                                               "weight_dtype": "auto", "memory_mode": "auto"}},
            {"id": "te", "node": "LoadTextEncoder", "inputs": {"file": _file(files["te"], "text_encoder", None), "family": "moss",
                                                               "weight_dtype": "auto", "device": "cpu", "vision": "auto"}},
            {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae", "flux2"), "family": "moss", "dtype": "fp32"}},
            {"id": "pos", "node": "TextEncodeMoss", "inputs": {"clip": {"$from": "te.clip"}, "text": PROMPT}},
            {"id": "neg", "node": "TextEncodeMoss", "inputs": {"clip": {"$from": "te.clip"}, "text": "worst quality, watermark"}},
            {"id": "empty", "node": "EmptyLatent", "inputs": {"arch": "moss", "preset": "custom", "width": SIZE, "height": SIZE, "batch": 1}},
        ]

    def lora(role: str, strength: float) -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": _file(files[role], "lora"),
                                                             "strength_model": strength, "strength_clip": 1.0, "apply": "auto"}}

    def sample(model: str, *, pos: str = "pos.conditioning", neg: str = "neg.conditioning", latent: str = "empty.latent",
               denoise: float = 1.0, tag: str = "") -> list[dict]:
        return [
            {"id": f"sample{tag}", "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": {"$from": pos},
                                                                 "negative": {"$from": neg}, "latent": {"$from": latent}, "seed": 7,
                                                                 "steps": 3, "cfg": 3.0, "sampler": "euler", "scheduler": "simple",
                                                                 "denoise": denoise}},
            {"id": f"decode{tag}", "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": f"sample{tag}.latent"},
                                                                   "tiled": False, "tile_size": 512, "overlap": 64}},
        ]

    first = sample("load.model", tag="0")
    encode = {"id": "enc", "node": "VAEEncode", "inputs": {"vae": {"$from": "vae.vae"}, "image": {"$from": "decode0.image"}, "tiled": False,
                                                           "tile_size": 512}}

    def refs(src: str, tag: str) -> list[dict]:
        out, last = [], src
        for n in (1, 2):
            out.append({"id": f"{tag}{n}", "node": "ReferenceLatent", "inputs": {"conditioning": {"$from": last}, "latent": {"$from": "enc.latent"}}})
            last = f"{tag}{n}.conditioning"
        return out

    edit_steps = [*first, encode, *refs("pos.conditioning", "rp"), *refs("neg.conditioning", "rn")]
    return {
        "base": [*load(), *sample("load.model")],
        "split": [*load("split"), *sample("load.model")],
        "int8": [*load("int8"), *sample("load.model")],
        "noskip": [*load(skip=-1), *sample("load.model")],
        "lora0": [*load(), lora("lora", 0.0), *sample("lora.model")],
        "lora1": [*load(), lora("lora", 1.0), *sample("lora.model")],
        "kohya1": [*load(), lora("kohya", 1.0), *sample("lora.model")],
        "edit0": [*load(), lora("edit_lora", 1.0), *sample("lora.model")],
        "edit": [*load(), lora("edit_lora", 1.0), *edit_steps, *sample("lora.model", pos="rp2.conditioning", neg="rn2.conditioning")],
        "img2img": [*load(), *first, encode, *sample("load.model", latent="enc.latent", denoise=0.5)],
    }


def dry(header: dict):
    """The MOSS DiT on meta from the header's shapes (prefix stripped, ignored keys left out, split q/k/v fused)."""
    from graft_core_dev.tiny.dry import dry_load

    from graft_core.families.moss.inspect import config_from_shapes, fused_shapes, is_ignored, prefix_of

    def convert(shapes):
        p = prefix_of(shapes)
        return fused_shapes({k[len(p):]: tuple(v) for k, v in shapes.items() if k.startswith(p) and not is_ignored(k[len(p):])})

    def build(shapes):
        from graft_core.families.moss.network import MossDiT

        return MossDiT(config_from_shapes(convert(shapes)))

    return dry_load(header, build, convert)

