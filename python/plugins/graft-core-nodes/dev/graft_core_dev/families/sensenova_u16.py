"""Harness file of SenseNova U1.6 (families/sensenova_u16) for `python -m graft_core_dev.check_family sensenova_u16`.

A tiny network in the ComfyUI single-file layout (bf16, the release's names) with a byte-level tokenizer of the release's special
tokens in the folder the declared download installs beside it (`sensenova-u1.6-tokenizer`). The chains make a picture from a
prompt (two seeds, a step LoRA in ComfyUI names, the same in the release's names, at strength 0), edit a picture and self-correct a given one through the family's nodes.
`dry` dry-loads the captured headers of the real files (`$GRAFT_SCRATCH_DIR/headers/sensenova_u16/`).
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "sensenova_u16"
PLUGIN = "python/plugins/graft-core-nodes"
EXAMPLES = ["assets/templates/sensenova-u1.6-text-to-image.graft", "assets/templates/sensenova-u1.6-edit.graft",
            "examples/sensenova-u1.6-8-step-lora.graft", "examples/sensenova-u1.6-4-step-lora.graft", "examples/sensenova-u1.6-self-correct.graft"]
MODEL_FOLDER = "diffusion_models"
DRY = ("model",)
NO_REGIONAL = True  # the family's nodes take a prompt, not conditioning
SHAPES = {"t2i": {"t2i.image": (1, 256, 320, 3)}, "t2i_seed2": {"t2i.image": (1, 256, 320, 3)}, "lora": {"t2i.image": (1, 256, 320, 3)},
          "lora_python": {"t2i.image": (1, 256, 320, 3)}, "lora0": {"t2i.image": (1, 256, 320, 3)}, "edit": {"edit.image": (1, 2048, 2048, 3)},
          "correct": {"sc.first_image": (1, 64, 64, 3), "sc.revised_image": (1, 64, 64, 3)}}  # the given picture; 8 tokens end before a revision
# the same LoRA in ComfyUI's names and in the release's own names gives the same picture; strength 0 is no LoRA
EQUAL = [("lora", "t2i.image", "lora_python", "t2i.image"), ("t2i", "t2i.image", "lora0", "t2i.image")]
DIFFERENT = [("t2i", "t2i.image", "t2i_seed2", "t2i.image"), ("t2i", "t2i.image", "lora", "t2i.image")]
# The registry tells a ComfyUI-named LoRA by its 4096 / 12288 widths, which the tiny one does not have: the scan checks the
# release-named copy (its *_mot_gen names), the Rust test sensenova_u16_loras the ComfyUI names at the real widths.
SPARSE = {"model": {"kind": "diffusion_model", "arch": "sensenova_u16"}, "lora_python": {"kind": "lora", "arch": "sensenova_u16"}}
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<IMG_CONTEXT>", "<img>", "</img>", "<think>", "</think>"]


def _config():
    from graft_core.families.sensenova_u16.network import NetConfig

    return NetConfig(vocab=272, hidden=64, layers=2, heads=4, kv_heads=2, head_dim=16, mlp=96, vision=32, pixel_hidden=32)


def _tokenizer(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    keep = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    chars, extra = [], 0
    for b in range(256):  # GPT-2's bytes_to_unicode
        chars.append(chr(b) if b in keep else chr(256 + extra))
        extra += b not in keep
    added = {s: 256 + i for i, s in enumerate(SPECIALS)}
    (folder / "vocab.json").write_text(json.dumps({c: i for i, c in enumerate(chars)}), encoding="utf-8")
    (folder / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    (folder / "added_tokens.json").write_text(json.dumps(added), encoding="utf-8")
    (folder / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "Qwen2Tokenizer", "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "unk_token": None,
        "added_tokens_decoder": {str(i): {"content": s, "special": True, "lstrip": False, "rstrip": False, "normalized": False, "single_word": False}
                                 for s, i in added.items()}}), encoding="utf-8")


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core.families.sensenova_u16.network import SenseNovaU16
    from graft_core_dev.tiny import writers

    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    net = SenseNovaU16(_config())
    sd = {}
    for k, v in net.state_dict().items():
        r = torch.randn(v.shape, generator=gen) * (0.15 if v.ndim > 1 else 0.05)
        sd[k] = 1 + r if "norm" in k else r
    files = {"model": writers.write_safetensors(root / "sensenova_u1.6_tiny_bf16.safetensors", sd, dtype=torch.bfloat16)}
    _tokenizer(root / "sensenova-u1.6-tokenizer")
    lora = {}
    for n in range(2):  # the 8-step file's ComfyUI names: the generation weights under the decoder layers' plain names
        for mod, (out, inp) in (("self_attn.q_proj", (64, 64)), ("mlp.down_proj", (64, 96))):
            key = f"diffusion_model.layers.{n}.{mod}"
            lora[f"{key}.lora_down.weight"] = torch.randn(4, inp, generator=gen) * 0.5
            lora[f"{key}.lora_up.weight"] = torch.randn(out, 4, generator=gen) * 0.5
            lora[f"{key}.alpha"] = torch.tensor(4.0)
    files["lora"] = writers.write_safetensors(root / "sensenova_u1.6_tiny_8step_lora.safetensors", lora, dtype=torch.bfloat16)
    python = {}  # the same tensors under the release's names
    for k, v in lora.items():
        k = k.replace("diffusion_model.", "language_model.model.").replace(".self_attn.q_proj.", ".self_attn.q_proj_mot_gen.")
        python[k.replace(".mlp.down_proj.", ".mlp_mot_gen.down_proj.")] = v
    files["lora_python"] = writers.write_safetensors(root / "sensenova_u1.6_tiny_8step_lora_python.safetensors", python, dtype=torch.bfloat16)
    return files


def _file(path: Path, kind: str = "diffusion_model") -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": "sensenova_u16"}


def _picture(h: int, w: int):
    import graft as g
    import torch
    from graft_worker import _protocol as p

    y, x = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    img = torch.stack([x, y, 0.5 * (x + y)], dim=-1)[None].contiguous()
    return p.ValueDesc(ty="Image", repr=p.ValueReprInline(value=g.ImageValue(tensor=img)))


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    load = {"id": "load", "node": "LoadSenseNovaU16", "inputs": {"file": _file(files["model"]), "weight_dtype": "auto", "memory_mode": "auto"}}
    model = {"$from": "load.model"}
    size = {"bucket": "4m", "aspect_ratio": "4:3", "width": 320, "height": 256}

    def t2i(seed: int = 3, src: dict = model) -> dict:
        return {"id": "t2i", "node": "SenseNovaTextToImage", "inputs": {"model": src, "prompt": "a red fox", "negative": "", **size, "steps": 2, "cfg": 4.0,
                                                                         "shift": 3.0, "seed": seed}}

    def lora(name: str = "lora", strength: float = 1.0) -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": model, "lora": _file(files[name], "lora"), "strength_model": strength,
                                                             "strength_clip": 1.0, "apply": "auto", "residency": "auto"}}

    edit = {"id": "edit", "node": "SenseNovaEdit", "inputs": {"model": model, "image": _picture(48, 48), "instruction": "make it blue", "width": 0, "height": 0,
                                                               "steps": 1, "cfg": 4.0, "image_cfg": 1.0, "shift": 3.0, "seed": 3}}
    correct = {"id": "sc", "node": "SenseNovaSelfCorrect", "inputs": {"model": model, "prompt": "a poster", "image": _picture(64, 64), "bucket": "4m",
                                                                       "aspect_ratio": "1:1", "width": 256, "height": 256, "steps": 1, "cfg": 4.0, "image_cfg": 1.0,
                                                                       "shift": 3.0, "seed": 3, "max_new_tokens": 8}}
    return {"loaders": [load], "t2i": [load, t2i()], "t2i_seed2": [load, t2i(4)], "lora": [load, lora(), t2i(3, {"$from": "lora.model"})],
            "lora_python": [load, lora("lora_python"), t2i(3, {"$from": "lora.model"})], "lora0": [load, lora(strength=0.0), t2i(3, {"$from": "lora.model"})],
            "edit": [load, edit], "correct": [load, correct]}


def dry(header: dict):
    from graft_core_dev.tiny.dry import DryReport, dry_load

    from graft_core.families.sensenova_u16 import loaders
    from graft_core.families.sensenova_u16.network import SenseNovaU16

    try:
        info = loaders.detect(header)
    except loaders.NotSenseNova as err:
        return DryReport(error=str(err))
    return dry_load({k[len(info.prefix):] if info.prefix else k: v for k, v in header.items() if not k.endswith(loaders.SKIPPED)},
                    lambda s: SenseNovaU16(info.config))
