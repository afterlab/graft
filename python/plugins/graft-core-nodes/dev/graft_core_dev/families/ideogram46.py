"""Harness file of the Ideogram 4.6 family (families/ideogram46): a tiny transformer in the single-file layout (bf16 and
int8 ConvRot), a tiny Qwen3-VL text model with the release's 36 layers (13 of them tapped), a tiny FLUX.2 VAE read in
Ideogram's latent space, a LoRA in the diffusers / PEFT layout (the 2-step DMD2 LoRA's to_q / to_out.0) and one in the
ComfyUI layout (fused qkv, adaln_modulation, alpha), and the chains: text to image, int8, CFG with a negative, LoRA 0 / 1
for both layouts, the 2- and 3-step variants, the caption node feeding the encoder, and an edit (Fit Ideogram 4.6
reference, VAE encode, Reference latent, snapback). The magic prompt needs a model that writes JSON, so it is not run
here (its prompts, parsing and hooks are in tests/test_ideogram46.py).
"""

from __future__ import annotations

from pathlib import Path

NAME = "ideogram46"
PLUGIN = "python/plugins/graft-core-nodes"
EXAMPLES = ["assets/templates/ideogram-4.6-text-to-image.graft", "assets/templates/ideogram-4.6-edit.graft",
            "examples/ideogram-4.6-2-step-lora.graft", "examples/ideogram-4.6-3-step-lora.graft"]
DRY = ("model", "int8")
MODEL_FOLDER = "ideogram46"
SIZE = 256  # pixels, the smallest side the model takes: a 16 x 16 token latent
TEXT_LAYERS = 36

_IMAGE = {"decode.image": (1, SIZE, SIZE, 3)}
SHAPES = {name: _IMAGE for name in ("dev", "int8", "cfg", "peft0", "peft1", "comfy0", "comfy1", "step2", "step3", "caption")}
SHAPES["edit"] = {"edecode.image": (1, SIZE, SIZE, 3), "snap.image": (1, SIZE, SIZE, 3)}
EQUAL = [("dev", "decode.image", "peft0", "decode.image"), ("dev", "decode.image", "comfy0", "decode.image")]
DIFFERENT = [("dev", "decode.image", "peft1", "decode.image"), ("dev", "decode.image", "comfy1", "decode.image"),
             ("dev", "decode.image", "cfg", "decode.image"), ("dev", "decode.image", "int8", "decode.image"),
             ("dev", "decode.image", "caption", "decode.image"), ("step2", "decode.image", "step3", "decode.image"),
             ("edit", "decode.image", "edit", "edecode.image")]
SPARSE = {"model": {"kind": "diffusion_model", "arch": "ideogram46"}, "int8": {"kind": "diffusion_model", "arch": "ideogram46"}}
PROMPT = 'a photo of a cat holding a sign that says "hello world"'


def tiny_config():
    from graft_core.families.ideogram46.network import NetConfig

    return NetConfig(layers=2, inner=256, head_dim=128, mlp_hidden=384, adaln_dim=32, text_dim=64 * 13)  # 13 taps of the tiny text model's 64


def tiny_state(seed: int) -> dict:
    import torch

    from graft_core.families.ideogram46.network import Ideogram46Transformer

    torch.manual_seed(seed)
    net = Ideogram46Transformer(tiny_config())
    with torch.no_grad():
        for name, p in net.named_parameters():
            if "norm" in name.rsplit(".", 2)[-2]:
                p.normal_(1.0, 0.1)
            else:
                p.normal_(0.0, 0.6 / max(1, p.shape[-1]) ** 0.5)
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def tiny_text(seed: int):
    import torch
    import transformers

    from graft_core.text.registry import FAMILIES
    from graft_core_dev.text_check import fill_tiny, tiny_config as text_config

    cfg = text_config("qwen3_vl")
    cfg.num_hidden_layers = TEXT_LAYERS
    cfg.intermediate_size = 128
    if hasattr(cfg, "layer_types"):
        cfg.layer_types = None
    torch.manual_seed(seed)
    return fill_tiny(getattr(transformers, FAMILIES["qwen3_vl"].model_class)(cfg), None)


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.families.moss import tiny_vae
    from graft_core_dev.tiny import writers

    root.mkdir(parents=True, exist_ok=True)
    state = tiny_state(seed)
    layers = sorted(k[: -len(".weight")] for k, v in state.items() if k.startswith("layers.") and k.endswith(".weight") and v.ndim == 2)
    files = {
        "model": writers.write_safetensors(root / "tiny-ideogram46-bf16.safetensors", {f"model.diffusion_model.{k}": v for k, v in state.items()},
                                           dtype=torch.bfloat16),
        "int8": writers.write_quantized(root / "tiny-ideogram46-int8.safetensors", state, "int8", convrot=16, layers=layers),
        "peft": writers.write_peft_lora(root / "tiny-ideogram46-dmd2.safetensors", {"layers.0.attention.to_q": (256, 256),
                                                                                  "layers.0.attention.to_out.0": (256, 256),
                                                                                  "layers.1.attention.to_v": (256, 256)},
                                        prefix="transformer.", rank=4, seed=seed + 3),
        "vae": writers.write_safetensors(root / "tiny-flux2-vae.safetensors", {k: v for k, v in tiny_vae(seed + 5).state_dict().items()
                                                                                if not k.endswith("num_batches_tracked")}),
    }
    gen = torch.Generator().manual_seed(seed + 4)
    comfy = {}
    for module, (out_f, in_f) in {"layers.1.attention.qkv": (768, 256), "layers.0.adaln_modulation": (1024, 32),
                                  "layers.0.feed_forward.w2": (256, 384)}.items():
        comfy[f"diffusion_model.{module}.lora_A.weight"] = torch.randn(8, in_f, generator=gen) * 0.3
        comfy[f"diffusion_model.{module}.lora_B.weight"] = torch.randn(out_f, 8, generator=gen) * 0.3
        comfy[f"diffusion_model.{module}.alpha"] = torch.tensor(4.0)
    files["comfy"] = writers.write_safetensors(root / "tiny-ideogram46-comfy-lora.safetensors", comfy, dtype=torch.bfloat16)
    enc = tiny_text(seed)
    te = {f"model.language_model.{k}": v.detach().clone() for k, v in enc.state_dict().items()}
    files["text"] = writers.write_safetensors(root / "tiny-qwen3vl-36.safetensors", te)
    return files


def _file(path: Path, kind: str, arch: str | None = NAME) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, **({"arch": arch} if arch else {})}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(role: str = "model", variant: str = "dev") -> list[dict]:
        return [{"id": "load", "node": "LoadIdeogram46Model", "inputs": {"file": _file(files[role], "diffusion_model"), "variant": variant,
                                                                     "weight_dtype": "auto", "memory_mode": "auto"}},
                {"id": "te", "node": "LoadTextEncoder", "inputs": {"file": _file(files["text"], "text_encoder", None), "family": NAME,
                                                                   "weight_dtype": "auto", "device": "cpu", "vision": "off"}},
                {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae", "flux2"), "family": NAME, "dtype": "fp32"}},
                {"id": "pos", "node": "TextEncodeIdeogram46", "inputs": {"clip": {"$from": "te.clip"}, "text": PROMPT}},
                {"id": "neg", "node": "TextEncodeIdeogram46", "inputs": {"clip": {"$from": "te.clip"}, "text": "blurry"}},
                {"id": "empty", "node": "EmptyLatent", "inputs": {"arch": NAME, "preset": "custom", "width": SIZE, "height": SIZE, "batch": 1}}]

    def sample(model: str, *, steps: int = 3, cfg: float = 1.0, pos: str = "pos.conditioning", latent: str = "empty.latent",
               tag: str = "") -> list[dict]:
        return [{"id": f"sample{tag}", "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": {"$from": pos},
                                                                     "negative": {"$from": "neg.conditioning"}, "latent": {"$from": latent},
                                                                     "seed": 7, "steps": steps, "cfg": cfg, "sampler": "euler",
                                                                     "scheduler": "ideogram_logit_normal", "denoise": 1.0}},
                {"id": f"{tag or ''}decode" if tag else "decode", "node": "VAEDecode",
                 "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": f"sample{tag}.latent"}, "tiled": False, "tile_size": 512,
                            "overlap": 64}}]

    def lora(role: str, strength: float) -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": _file(files[role], "lora"),
                                                             "strength_model": strength, "strength_clip": 0.0, "apply": "auto"}}

    caption = {"id": "cap", "node": "Ideogram46Caption", "inputs": {"description": "A cat holds a cardboard sign.", "style": "photo",
                                                                   "look": "50 mm lens", "aesthetics": "warm", "lighting": "window light",
                                                                   "medium": "photograph", "colours": "#C0A080", "background": "a kitchen",
                                                                   "elements": "text: hello world | black marker\na ginger cat"}}
    capenc = {"id": "cpos", "node": "TextEncodeIdeogram46", "inputs": {"clip": {"$from": "te.clip"}, "text": {"$from": "cap.text"}}}
    edit = [{"id": "fit", "node": "FitIdeogram46Reference", "inputs": {"image": {"$from": "decode.image"}, "width": 0, "height": 0}},
            {"id": "enc", "node": "VAEEncode", "inputs": {"vae": {"$from": "vae.vae"}, "image": {"$from": "fit.image"}, "tiled": False,
                                                          "tile_size": 512}},
            {"id": "epos", "node": "TextEncodeIdeogram46", "inputs": {"clip": {"$from": "te.clip"}, "text": "make the sign red"}},
            {"id": "ref", "node": "ReferenceLatent", "inputs": {"conditioning": {"$from": "epos.conditioning"}, "latent": {"$from": "enc.latent"}}},
            *sample("load.model", pos="ref.conditioning", latent="fit.latent", tag="e"),
            {"id": "snap", "node": "Ideogram46Snapback", "inputs": {"image": {"$from": "edecode.image"}, "reference": {"$from": "decode.image"},
                                                                    "enabled": True, "threshold": 15.0, "blur": 8.0, "feather": 60.0}}]
    return {
        "dev": [*load(), *sample("load.model")],
        "int8": [*load("int8"), *sample("load.model")],
        "cfg": [*load(), *sample("load.model", cfg=2.5)],
        "peft0": [*load(), lora("peft", 0.0), *sample("lora.model")],
        "peft1": [*load(), lora("peft", 1.0), *sample("lora.model")],
        "comfy0": [*load(), lora("comfy", 0.0), *sample("lora.model")],
        "comfy1": [*load(), lora("comfy", 1.0), *sample("lora.model")],
        "step2": [*load(variant="2step"), lora("peft", 1.0), *sample("lora.model", steps=2)],
        "step3": [*load(variant="3step"), lora("comfy", 1.0), *sample("lora.model", steps=3)],
        "caption": [*load(), caption, capenc, *sample("load.model", pos="cpos.conditioning")],
        "edit": [*load(), *sample("load.model"), *edit],
    }


def dry(header: dict):
    """The transformer on meta, sized from the header, against the loader's key conversion."""
    from graft_core_dev.tiny.dry import dry_load

    from graft_core.families.ideogram46.inspect import SKIPPED, detect, network_name

    info = detect(header)

    def build(shapes):
        from graft_core.families.ideogram46.network import Ideogram46Transformer

        return Ideogram46Transformer(info.config)

    def convert(shapes):
        return {network_name(k, info.prefix): s for k, s in shapes.items() if k.startswith(info.prefix) and not k.endswith(SKIPPED)}

    return dry_load(header, build, convert)
