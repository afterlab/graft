"""Harness file of the FLUX 3 family (graft.flux2): tiny transformer, text encoder, VAE and upsampler, chains, dry loads.

The tiny transformer is diffusers' `Flux3Transformer2DModel` at width 128 (one head of 128, one mode block per mode, one
single block, text 8 x 64 = 512 wide) with seeded weights, written under the release's BFL names (the inverse of
diffusers' converter, `to_bfl`) as a flow-map file (with `ref_time_in`), a base file (without) and a GGUF Q8_0 copy; a
kohya LoRA on it; a 36-layer Qwen3-VL text encoder 64 wide (the recipe taps layers 4 ... 32); the FLUX.2 harness's tiny
VAE; a tiny Qwen3.5 LLM (the upsampler node takes no other) as the upsampler with a system_prompts.json of placeholder text beside it. The chains run on the core
pack and this pack together (the FLUX.2 harness's host).
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "flux3"
PLUGIN = "python/plugins/graft-flux2"
EXAMPLES = ["examples/flux3-klein.graft", "examples/flux3-klein-edit.graft", "examples/flux3-klein-base.graft", "examples/flux3-upsampler.graft"]
DRY = ("model", "base", "gguf")
MODEL_FOLDER = "flux3"
SIZE = 64
TE_LAYERS = 36
TE_HIDDEN = 64

_DECODE = {"decode.image": (1, SIZE, SIZE, 3)}
SHAPES = {"loader": {"empty.latent": (1, 128, SIZE // 16, SIZE // 16)},
          **{n: _DECODE for n in ("klein", "base", "gguf", "lora0", "lora1", "edit", "img2img", "layout", "upsample")}}
EQUAL = [("klein", "decode.image", "lora0", "decode.image")]
DIFFERENT = [("klein", "decode.image", "lora1", "decode.image"), ("klein", "decode.image", "edit", "decode.image"),
             ("klein", "decode.image", "layout", "decode.image"), ("klein", "decode.image", "base", "decode.image"),
             ("klein", "cond.conditioning", "upsample", "cond.conditioning")]
SPARSE = {"vae": {"kind": "vae", "arch": "flux2"}}

CONFIG = {"in_channels": 128, "cond_in_channels": 128, "num_layers": 1, "num_single_layers": 1, "attention_head_dim": 128,
          "num_attention_heads": 1, "joint_attention_dim": 8 * TE_HIDDEN, "timestep_channels": 256, "mlp_ratio": 3.0,
          "axes_dims_rope": [32, 32, 32, 32], "rope_theta": 10000, "eps": 1e-6, "flow_map": True}

_EXACT = {"timestep_embedder.linear_1.weight": "time_in.in_layer.weight", "timestep_embedder.linear_2.weight": "time_in.out_layer.weight",
          "target_timestep_embedder.linear_1.weight": "ref_time_in.in_layer.weight",
          "target_timestep_embedder.linear_2.weight": "ref_time_in.out_layer.weight", "proj_out.weight": "final_layer.image.linear.weight",
          "norm_out.linear.weight": "final_layer.image.adaLN_modulation.1.weight"}
_PREFIX = {"x_embedders.": "emb_in.", "context_embedder.": "txt_in.", "mode_blocks.": "content_mode_blocks.",
           "single_transformer_blocks.": "single_blocks."}
_SUFFIX = {"attn.to_q.weight": "q_proj.weight", "attn.to_k.weight": "k_proj.weight", "attn.to_v.weight": "v_proj.weight",
           "attn.to_out.0.weight": "attn_out.weight", "attn.norm_q.weight": "norm.query_norm.scale", "attn.norm_k.weight": "norm.key_norm.scale",
           "ff.linear_in.weight": "mlp_in.weight", "ff.linear_out.weight": "mlp_out.weight"}


def to_bfl(state: dict) -> dict:
    """diffusers names -> the release's BFL names (the inverse of `convert_flux3_transformer_checkpoint_to_diffusers`)."""
    import torch

    out = {}
    for key, value in state.items():
        if key in _EXACT:
            if key == "norm_out.linear.weight":
                scale, shift = value.chunk(2, dim=0)
                value = torch.cat([shift, scale], dim=0)
            out[_EXACT[key]] = value
            continue
        new = key
        for a, b in _PREFIX.items():
            if new.startswith(a):
                new = b + new[len(a):]
                break
        for a, b in _SUFFIX.items():
            if new.endswith(a):
                new = new[: -len(a)] + b
                break
        out[new.replace(".linear.weight", ".lin.weight")] = value
    return out


def tiny_state(seed: int, flow_map: bool = True) -> dict:
    import torch
    from diffusers.models.transformers.transformer_flux3 import Flux3Transformer2DModel

    torch.manual_seed(seed)
    model = Flux3Transformer2DModel.from_config({**CONFIG, "flow_map": flow_map})
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("norm_q.weight", "norm_k.weight")):
                p.normal_(1.0, 0.1)
            else:
                p.normal_(0.0, 0.05)
        model.proj_out.weight.mul_(0.05)  # a small velocity: the attention check's bf16 tolerance sees kernels, not rounding
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _tiny_te(seed: int):
    import graft_core_dev.text_check as tc
    from graft_core_dev.vision_check import tiny_vl

    original = tc.tiny_config

    def deep(fam: str):
        cfg = original(fam)
        cfg.num_hidden_layers = TE_LAYERS
        return cfg

    tc.tiny_config = deep
    try:
        return tiny_vl("qwen3_vl", seed=seed)
    finally:
        tc.tiny_config = original


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.text_check import tiny_model
    from graft_core_dev.tiny import writers
    from graft_core_dev.vision_check import write_vl
    from graft_flux2_dev.families import flux2 as f2

    root.mkdir(parents=True, exist_ok=True)
    klein = to_bfl(tiny_state(seed, flow_map=True))
    base = {k: v for k, v in to_bfl(tiny_state(seed + 1, flow_map=False)).items()}
    llm = tiny_model("qwen3_5", seed=seed + 6)
    (root / "upsampler").mkdir(exist_ok=True)
    prompts = {m: f"Placeholder {m} system text for the tiny upsampler." for m in ("t2i", "i2i", "t2i_bbox", "i2i_bbox")}
    (root / "upsampler" / "system_prompts.json").write_text(json.dumps(prompts), encoding="utf-8")
    lora_targets = {"single_blocks_0_q_proj": (128, 128), "content_mode_blocks_image_0_mlp_in": (768, 128), "txt_mode_blocks_0_attn_out": (128, 128)}
    files = {
        "model": writers.write_safetensors(root / "tiny-flux3-klein.safetensors", klein, dtype=torch.bfloat16),
        "base": writers.write_safetensors(root / "tiny-flux3-klein-base.safetensors", base, dtype=torch.bfloat16),
        "gguf": writers.write_gguf_q8_0(root / "tiny-flux3-klein-Q8_0.gguf", klein, arch="flux"),
        "lora": writers.write_kohya_lora(root / "tiny-flux3-lora.safetensors", lora_targets, prefix="lora_unet_", seed=seed + 4),
        "te": write_vl("qwen3_vl", _tiny_te(seed + 2), root)["vl"],
        "vae": writers.write_safetensors(root / "tiny-flux2-vae.safetensors", {k: v for k, v in f2._tiny_vae(seed + 3).state_dict().items()
                                                                                if not k.endswith("num_batches_tracked")}),
        "llm": writers.write_safetensors(root / "upsampler" / "tiny-upsampler.safetensors", {f"model.{k}": v for k, v in llm.state_dict().items()}),
    }
    return files


def _file(path: Path, kind: str, arch: str | None = None) -> dict:
    out = {"path": str(path), "name": path.name, "kind": kind}
    return {**out, "arch": arch} if arch else out


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(role: str = "model") -> dict:
        return {"id": "load", "node": "LoadFlux3Model", "inputs": {"file": _file(files[role], "diffusion_model"), "weight_dtype": "auto",
                                                                   "memory_mode": "auto"}}

    te = {"id": "te", "node": "LoadFlux3TextEncoder", "inputs": {"file": _file(files["te"], "text_encoder"), "weight_dtype": "auto", "device": "auto"}}
    vae = [{"id": "vae0", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae", "flux2"), "dtype": "fp32"}},
           {"id": "vae", "node": "Flux3VAE", "inputs": {"vae": {"$from": "vae0.vae"}}}]
    empty = {"id": "empty", "node": "EmptyFlux3Latent", "inputs": {"width": SIZE, "height": SIZE, "batch": 1}}

    def lora(strength: float) -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": _file(files["lora"], "lora"),
                                                             "strength_model": strength, "strength_clip": 0.0}}

    def rest(model: str, *, cfg: float = 1.0, cond: str = "cond.conditioning", latent: str = "empty.latent", denoise: float = 1.0,
             sid: str = "sample", did: str = "decode", steps: int = 3) -> list[dict]:
        return [
            {"id": sid, "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": {"$from": cond}, "negative": {"$from": "neg.conditioning"},
                                                      "latent": {"$from": latent}, "seed": 7, "steps": steps, "cfg": cfg, "sampler": "euler",
                                                      "scheduler": "simple", "denoise": denoise}},
            {"id": did, "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": f"{sid}.latent"}, "tiled": False}},
        ]

    def prompt(text: str = "a red fox in snow, frame-left", layout: str | None = None) -> list[dict]:
        cond = {"id": "cond", "node": "TextEncodeFlux3", "inputs": {"clip": {"$from": "te.clip"}, "text": text}}
        if layout:
            cond["inputs"]["layout"] = {"$from": layout}
        return [te, cond, {"id": "neg", "node": "TextEncodeFlux3", "inputs": {"clip": {"$from": "te.clip"}, "text": ""}}, *vae, empty]

    boxes = [{"id": "box1", "node": "Flux3LayoutBox", "inputs": {"id": "fox_1", "description": "a red fox", "box": "0.1, 0.2, 0.5, 0.9",
                                                                  "source": "target"}},
             {"id": "box2", "node": "Flux3LayoutBox", "inputs": {"layout": {"$from": "box1.layout"}, "id": "En_Text_1",
                                                                  "description": "the word \"SNOW\" in white capitals", "box": "0.6, 0.1, 0.95, 0.3",
                                                                  "source": "target"}}]
    first = rest("load.model", sid="sample0", did="decode0")
    ref = [{"id": "prep", "node": "Flux3ReferenceImage", "inputs": {"image": {"$from": "decode0.image"}, "references": "several"}},
           {"id": "enc", "node": "VAEEncode", "inputs": {"vae": {"$from": "vae.vae"}, "image": {"$from": "prep.image"}, "tiled": False}},
           {"id": "ref1", "node": "ReferenceLatent", "inputs": {"conditioning": {"$from": "cond.conditioning"}, "latent": {"$from": "enc.latent"}}},
           {"id": "ref2", "node": "ReferenceLatent", "inputs": {"conditioning": {"$from": "ref1.conditioning"}, "latent": {"$from": "enc.latent"}}}]
    up = [{"id": "llm", "node": "LoadFlux3Upsampler", "inputs": {"file": _file(files["llm"], "text_encoder"), "weight_dtype": "auto", "device": "auto"}},
          *boxes,
          {"id": "up", "node": "Flux3PromptUpsample", "inputs": {"llm": {"$from": "llm.llm"}, "prompt": "a fox", "layout": {"$from": "box2.layout"},
                                                                 "max_new_tokens": 12}}]
    up_prompt = prompt()
    up_prompt[1] = {"id": "cond", "node": "TextEncodeFlux3", "inputs": {"clip": {"$from": "te.clip"}, "text": {"$from": "up.prompt"}}}
    return {
        "loader": [load(), empty],
        "klein": [load(), *prompt(), *rest("load.model")],
        "base": [load("base"), *prompt(), *rest("load.model", cfg=3.5)],
        "gguf": [load("gguf"), *prompt(), *rest("load.model")],
        "lora0": [load(), lora(0.0), *prompt(), *rest("lora.model")],
        "lora1": [load(), lora(1.0), *prompt(), *rest("lora.model")],
        "edit": [load(), *prompt(), *first, *ref, *rest("load.model", cond="ref2.conditioning")],
        "img2img": [load(), *prompt(), *first, *ref[:2], *rest("load.model", latent="enc.latent", denoise=0.5)],
        "layout": [load(), *boxes, *prompt(layout="box2.layout"), *rest("load.model")],
        "upsample": [load(), *up, *up_prompt, *rest("load.model")],
    }


def dry(header: dict):
    """The FLUX 3 transformer on meta, config from the header's shapes, against the converter's names."""
    from graft_core_dev.tiny.dry import dry_load

    from graft_flux2.flux3.network import PREFIXES, Flux3Network, config_from_shapes, diffusers_names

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
        return Flux3Network.from_config(config_from_shapes(strip(shapes)))

    return dry_load(header, build, lambda shapes: diffusers_names(strip(shapes)))


from graft_flux2_dev.families import flux2 as _flux2  # noqa: E402,F401  (installs the two-pack host)
