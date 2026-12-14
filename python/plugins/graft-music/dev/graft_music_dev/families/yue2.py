"""check_family harness of YuE2: a tiny model folder (random weights at the real vocabulary, so the protocol ids stay
valid), a tiny byte-level tokenizer, a tiny YuE2 VAE, and chains through every stage (plan, semantic, synthesize,
decode) for cot full (planned score), melody (given score) and off (guidance on, upstream's bf16 path).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

NAME = "yue2"
PLUGIN = "python/plugins/graft-music"
EXAMPLES: list[str] = []  # the example also needs graft.media (Save audio clip), which check_family's validate run does not load
MODEL_FOLDER = "music"
DRY = ("weights", "vae")
SCORE = "X:1\nM:4/4\nL:1/8\nK:C\nV: Vocal\nCDEF GABc|\n"

FRAMES = {"song": 50, "given": 25, "off": 25}
SHAPES = {name: {"synth.latent": (1, 64, n), "decode.audio": (1, 2, n * 1920 - 64)} for name, n in FRAMES.items()}
DIFFERENT = [("song", "plan.abc", "given", "plan.abc")]

TINY = {"hidden": 32, "layers": 2, "heads": 2, "kv_heads": 1, "head_dim": 16, "intermediate": 48}


def _ranks() -> bytes:
    tokens = [bytes([b]) for b in range(256)] + [b"  ", b"e ", b"th", b"the", b"in", b"er", b" t", b"C D", b"|\n"]
    seen, out = set(), []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return b"\n".join(base64.b64encode(t) + b" " + str(i).encode() for i, t in enumerate(out)) + b"\n"


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.tiny import writers
    from graft_music.yue2.network import Config, YuE2
    from graft_music.yue2.vae import YuE2VAE

    torch.manual_seed(seed)
    cfg = Config(**TINY, max_latent_frames=512)
    lm = YuE2(cfg)
    state = {k: (torch.randn_like(v) * 0.05 if not k.endswith(("norm.weight", ".pe")) else v) for k, v in lm.state_dict().items()}
    folder = root / "yue2-tiny"
    weights = writers.write_safetensors(folder / "model.safetensors", state, dtype=torch.bfloat16)
    (folder / "config.json").write_text(json.dumps({"model_type": "yue2", "architectures": ["YuE2ForCausalLM"], "rms_norm_eps": 1e-6,
                                                    "rope_theta": 1000000.0, "timestep_shift": 1.0}), encoding="utf-8")
    (folder / "qwen.tiktoken").write_bytes(_ranks())
    vae = YuE2VAE(ch=2, latent=64)
    vstate = {k: (v.abs() + 0.5 if k.endswith("weight_g") else v * 0.1 if k.endswith(("alpha", "beta")) else v) for k, v in vae.state_dict().items()}
    vae_file = writers.write_safetensors(root / "yue2-vae-tiny.safetensors", vstate, dtype=torch.float32)
    return {"model": folder, "weights": weights, "vae": vae_file}


def _load(files: dict[str, Path]) -> dict:
    return {"id": "load", "node": "LoadYuE2", "inputs": {
        "model": {"path": str(files["model"]), "name": files["model"].name, "kind": "music_model", "arch": "yue2"},
        "vae": {"path": str(files["vae"]), "name": files["vae"].name, "kind": "vae", "arch": "yue2"}, "dtype": "fp32"}}


def _stages(cot: str, seconds: float, abc: str = "", steps: int = 2) -> list[dict]:
    plan = {"model": {"$from": "load.model"}, "style": "pop, piano, female voice", "lyrics": "[Verse]\nthe light in the rain",
            "cot": cot, "abc": abc, "seed": 7, "max_tokens": 24}
    return [{"id": "plan", "node": "YuE2Plan", "inputs": plan},
            {"id": "semantic", "node": "YuE2Semantic", "inputs": {"model": {"$from": "load.model"}, "plan": {"$from": "plan.plan"},
                                                                   "max_seconds": seconds}},
            {"id": "synth", "node": "YuE2Synthesize", "inputs": {"model": {"$from": "load.model"}, "tokens": {"$from": "semantic.tokens"},
                                                                  "steps": steps}},
            {"id": "decode", "node": "YuE2Decode", "inputs": {"vae": {"$from": "load.vae"}, "latent": {"$from": "synth.latent"}}}]


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    return {"song": [_load(files), *_stages("full", 2.0)],
            "given": [_load(files), *_stages("melody", 1.0, SCORE)],
            "off": [_load(files), *_stages("off", 1.0, steps=1)]}


def dry(header: dict):
    """The YuE2 network (a model.safetensors header) or the YuE2 VAE, on meta, sized from the header."""
    from graft_core_dev.tiny.dry import dry_load

    shapes = {k: tuple(getattr(v, "shape", v)) for k, v in header.items()}
    if "llm2vae.weight" in shapes:
        def build(s):
            from graft_music.yue2.network import Config, YuE2

            return YuE2(Config.from_shapes(s))
    else:
        def build(s):
            from graft_music.yue2.vae import YuE2VAE, config

            cfg = config(s)
            if cfg is None:
                raise ValueError("not a YuE2 VAE header")
            return YuE2VAE(cfg["channels"], cfg["latent"], encoder=cfg["encoder"])
    return dry_load(header, build)
