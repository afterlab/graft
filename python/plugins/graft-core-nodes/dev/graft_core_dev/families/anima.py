"""Harness file of the Anima family (families/anima): tiny DiT + LLM adapter in the release (`net.`) and Civitai
(`model.diffusion_model.`) layouts and as fp8, a tiny Qwen3 encoder (text_check's), a tiny Wan 2.1-layout VAE, PEFT and
kohya LoRAs, and the chains. Captured headers (`$GRAFT_SCRATCH_DIR/headers/anima/*.header.json`) are dry-loaded.

The tiny files keep every real key name and the 16-channel latent; widths shrink (DiT 64 wide, 2 blocks, adapter 64 wide,
2 blocks, the T5 vocabulary of 32128 kept so real token ids index it).
"""

from __future__ import annotations

import os
from pathlib import Path

NAME = "anima"
PLUGIN = "python/plugins/graft-core-nodes"
# The image-to-image template needs a picture, so it is not validated here.
EXAMPLES = ["examples/anima.graft", "examples/anima-turbo.graft", "assets/templates/anima-text-to-image.graft",
            "assets/templates/anima-hires-fix.graft"]
DRY = ("model", "merge", "fp8")
MODEL_FOLDER = "anima"
SIZE = 64

_CHAINS = ("base", "merge", "fp8", "lora0", "lora1", "kohya1", "euler", "img2img")
SHAPES = {name: {"decode.image": (1, SIZE, SIZE, 3)} for name in _CHAINS}
EQUAL = [("base", "decode.image", "merge", "decode.image"), ("base", "decode.image", "lora0", "decode.image")]
DIFFERENT = [("base", "decode.image", "lora1", "decode.image"), ("base", "decode.image", "kohya1", "decode.image"),
             ("base", "decode.image", "euler", "decode.image"), ("base", "pos.conditioning", "base", "plain.conditioning")]
SPARSE = {"model": {"kind": "diffusion_model", "arch": "anima"}, "merge": {"kind": "diffusion_model", "arch": "anima"},
          "lora": {"kind": "lora", "arch": "anima"}, "kohya": {"kind": "lora", "arch": "anima"}}
PROMPT = "masterpiece, 1girl, (smile:1.6), kirby \\(series\\), [blurry]"


def tiny_config():
    from graft_core.families.anima.network import AdapterConfig, AnimaConfig

    return AnimaConfig(dim=64, heads=2, head_dim=32, layers=2, mlp=128, context_dim=64, adaln_lora=16,
                       adapter=AdapterConfig(dim=64, source_dim=64, layers=2, heads=2, vocab=32128, mlp=128))


def tiny_dit_state(seed: int) -> dict:
    import torch

    from graft_core.families.anima.network import AnimaDiT

    torch.manual_seed(seed)
    model = AnimaDiT(tiny_config())
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith("_norm.weight") or name.endswith("norm_self_attn.weight") \
                    or name.endswith("norm_cross_attn.weight") or name.endswith("norm_mlp.weight"):
                p.normal_(1.0, 0.1)
            else:
                p.normal_(0.0, 0.08)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def tiny_vae_state(seed: int) -> dict:
    import torch

    from graft_core.components.vae.wan import WanVAE, WanVaeConfig

    torch.manual_seed(seed + 2)
    cfg = WanVaeConfig(z_dim=16, enc_dim=8, dec_dim=8, dim_mult=(1, 2, 4, 4), num_res_blocks=1, temporal_down=(False, True, True),
                       in_channels=3, out_channels=3, kt=3, residual=False, has_encoder=True)
    vae = WanVAE(cfg)
    with torch.no_grad():
        for name, p in vae.named_parameters():
            if name.endswith("gamma") or name.endswith("norm.weight"):
                p.fill_(1.0)
            elif p.dim() > 1:
                p.normal_(0.0, 0.5 / max(1.0, p[0].numel() ** 0.5))
            else:
                p.zero_()
    return {k: v.detach().clone() for k, v in vae.state_dict().items()}


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.text_check import tiny_model, write_layouts
    from graft_core_dev.tiny import writers

    root.mkdir(parents=True, exist_ok=True)
    dit = tiny_dit_state(seed)
    targets = {"blocks.0.self_attn.q_proj": (64, 64), "blocks.1.cross_attn.v_proj": (64, 64), "blocks.0.mlp.layer1": (128, 64),
               "llm_adapter.blocks.0.cross_attn.q_proj": (64, 64)}
    files = {
        "model": writers.write_safetensors(root / "tiny-anima.safetensors", {f"net.{k}": v for k, v in dit.items()}, dtype=torch.bfloat16),
        "merge": writers.write_safetensors(root / "tiny-anima-merge.safetensors",
                                           {f"model.diffusion_model.{k}": v for k, v in dit.items()}, dtype=torch.bfloat16),
        "fp8": writers.write_fp8(root / "tiny-anima-fp8.safetensors", {f"net.{k}": v for k, v in dit.items()}),
        "vae": writers.write_safetensors(root / "tiny-qwen-image-vae.safetensors", tiny_vae_state(seed), dtype=torch.bfloat16),
        "lora": writers.write_peft_lora(root / "tiny-anima-lora.safetensors", targets, prefix="diffusion_model.", rank=4, seed=seed + 3),
        "kohya": writers.write_kohya_lora(root / "tiny-anima-kohya.safetensors", targets, rank=4, seed=seed + 4),
    }
    te = write_layouts("qwen3", tiny_model("qwen3", seed), root / "te")
    files["te"] = te["hf"]
    # graft validate resolves the examples' Qwen3 0.6B slot (subtype qwen3_06b) to a sparse file of the real header, when captured
    captured = sorted((Path(os.environ.get("GRAFT_SCRATCH_DIR", "")) / "headers" / "anima-te").glob("*.header.json"))
    if captured:
        from graft_core_dev.tiny.sparse import sparse_file

        files["te_header"] = sparse_file(captured[0], root / "qwen3-06b-header-only.safetensors")
    return files


def _file(path: Path, kind: str, arch: str | None = "anima") -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, **({"arch": arch} if arch else {})}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(role: str = "model") -> list[dict]:
        return [
            {"id": "load", "node": "LoadAnimaModel", "inputs": {"file": _file(files[role], "diffusion_model"), "weight_dtype": "auto",
                                                               "memory_mode": "auto"}},
            {"id": "te", "node": "LoadTextEncoder", "inputs": {"file": _file(files["te"], "text_encoder", None), "family": "anima",
                                                               "weight_dtype": "auto", "device": "cpu", "vision": "auto"}},
            {"id": "vfile", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae", "qwen_image"), "family": "auto", "dtype": "fp32"}},
            {"id": "vae", "node": "AnimaVAE", "inputs": {"vae": {"$from": "vfile.vae"}}},
        ]

    def lora(role: str, strength: float) -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": _file(files[role], "lora"),
                                                             "strength_model": strength, "strength_clip": 1.0, "apply": "auto"}}

    def rest(model: str, *, sampler: str = "er_sde", latent: str = "empty.latent", denoise: float = 1.0, tag: str = "") -> list[dict]:
        return [
            {"id": f"pos{tag}", "node": "TextEncodeAnima", "inputs": {"clip": {"$from": "te.clip"}, "text": PROMPT}},
            {"id": f"neg{tag}", "node": "TextEncodeAnima", "inputs": {"clip": {"$from": "te.clip"}, "text": ""}},
            {"id": f"sample{tag}", "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": {"$from": f"pos{tag}.conditioning"},
                                                                 "negative": {"$from": f"neg{tag}.conditioning"}, "latent": {"$from": latent},
                                                                 "seed": 7, "steps": 3, "cfg": 4.0, "sampler": sampler,
                                                                 "scheduler": "simple", "denoise": denoise}},
            {"id": f"decode{tag}", "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": f"sample{tag}.latent"},
                                                                   "tiled": False, "tile_size": 512, "overlap": 64}},
        ]

    empty = {"id": "empty", "node": "EmptyLatent", "inputs": {"arch": "anima", "preset": "custom", "width": SIZE, "height": SIZE, "batch": 1}}
    plain = {"id": "plain", "node": "TextEncodeAnima", "inputs": {"clip": {"$from": "te.clip"}, "text": "masterpiece, 1girl, smile"}}
    return {
        "base": [*load(), empty, *rest("load.model"), plain],
        "merge": [*load("merge"), empty, *rest("load.model")],
        "fp8": [*load("fp8"), empty, *rest("load.model")],
        "lora0": [*load(), lora("lora", 0.0), empty, *rest("lora.model")],
        "lora1": [*load(), lora("lora", 1.0), empty, *rest("lora.model")],
        "kohya1": [*load(), lora("kohya", 1.0), empty, *rest("lora.model")],
        "euler": [*load(), empty, *rest("load.model", sampler="euler")],
        "img2img": [*load(), empty, *rest("load.model"),
                    {"id": "enc", "node": "VAEEncode", "inputs": {"vae": {"$from": "vae.vae"}, "image": {"$from": "decode.image"},
                                                                  "tiled": False, "tile_size": 512}},
                    *rest("load.model", latent="enc.latent", denoise=0.5, sampler="euler", tag="2")],
    }


def dry(header: dict):
    """The Anima DiT on meta from the header's shapes (prefix stripped, training-state keys left out)."""
    from graft_core_dev.tiny.dry import dry_load

    from graft_core.families.anima.inspect import config_from_shapes, is_ignored, prefix_of

    def convert(shapes):
        p = prefix_of(shapes)
        return {k[len(p):]: tuple(v) for k, v in shapes.items() if k.startswith(p) and not is_ignored(k[len(p):])}

    def build(shapes):
        from graft_core.families.anima.network import AnimaDiT

        return AnimaDiT(config_from_shapes(convert(shapes)))

    return dry_load(header, build, convert)
