"""Harness file of Overtone for `python -m graft_core_dev.check_family overtone`.

Tiny random files in the release's layout (fp16 tensors, `arch` and `sample_rate` in the metadata, the JSON beside each): a base and a small
network of the sizes of the tests. The chains restore a 0.5 s mono clip at 44.1 kHz and a 3 s stereo clip at 48 kHz (two chunks) through each model.
`dry` dry-loads the captured headers of the real files (`$GRAFT_SCRATCH_DIR/headers/overtone/`).
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "overtone"
PLUGIN = "python/plugins/graft-restore"
EXAMPLES: list[str] = []  # the examples need graft.media (video and audio nodes): validate them with graft-media in GRAFT_PLUGIN_DIRS
MODEL_FOLDER = "diffusion_models"
DRY = ("base", "small")
NO_REGIONAL = True  # the regional-prompt check masks a picture; this family restores sound
SHAPES = {"base": {"restore.audio": (1, 2, 24000)}, "small": {"restore.audio": (1, 2, 24000)}, "base_seed2": {"restore.audio": (1, 2, 24000)},
          "base_steps4": {"restore.audio": (1, 2, 24000)}, "long": {"restore.audio": (1, 2, 144000)}}
DIFFERENT = [("base", "restore.audio", "base_seed2", "restore.audio"), ("base", "restore.audio", "base_steps4", "restore.audio"),
             ("base", "restore.audio", "small", "restore.audio")]
SPARSE = {"base": {"kind": "diffusion_model", "arch": "overtone"}, "small": {"kind": "diffusion_model", "arch": "overtone"}}

CONFIGS = {
    "base": {"arch": "base", "dim": 32, "depth": 2, "num_heads": 2, "ffn_dim": 48, "t_emb_dim": 32, "in_channels": 4, "c1": 8, "c2": 16, "low_split_256": 96,
             "use_gate": True, "time_window": None},
    "small": {"arch": "small", "dim": 32, "depth": 2, "num_heads": 2, "ffn_dim": 48, "t_emb_dim": 32, "in_channels": 4, "base_ch": 8, "time_window": None},
}


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.tiny import writers
    from graft_restore.overtone import network

    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    files = {}
    for name, config in CONFIGS.items():
        net = network.build(network.Config.from_json(config))
        sd = {}
        for k, v in net.state_dict().items():
            r = torch.randn(v.shape, generator=gen) * (0.1 if v.ndim > 1 else 0.05)
            sd[k] = 1 + r if "norm" in k and k.endswith("weight") else r
        files[name] = writers.write_safetensors(root / f"overtone-{name}.safetensors", sd, dtype=torch.float16,
                                                metadata={"arch": name, "sample_rate": "48000", "format": "pt"})
        (root / f"overtone-{name}.json").write_text(json.dumps(config), encoding="utf-8")
    return files


def _audio(seconds: float, rate: int, channels: int):
    import graft as g
    import torch
    from graft_worker import _protocol as p

    t = torch.arange(int(seconds * rate)) / rate
    wave = torch.stack([0.3 * torch.sin(2 * torch.pi * (220 + 40 * c) * t) + 0.05 * torch.sin(2 * torch.pi * 5000 * t) for c in range(channels)])
    return p.ValueDesc(ty="Audio", repr=p.ValueReprInline(value=g.AudioValue(waveform=wave[None].contiguous(), sample_rate=rate)))


def _file(path: Path) -> dict:
    return {"path": str(path), "name": path.name, "kind": "diffusion_model", "arch": "overtone"}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    short, long = _audio(0.5, 44100, 1), _audio(3.0, 48000, 2)

    def restore(model: str, audio, seed: int = 3, steps: int = 2) -> list[dict]:
        return [{"id": "load", "node": "LoadOvertoneModel", "inputs": {"file": _file(files[model]), "dtype": "auto"}},
                {"id": "restore", "node": "OvertoneRestoreAudio", "inputs": {"model": {"$from": "load.model"}, "audio": audio, "steps": steps, "seed": seed}}]

    # The first chain runs in a worker process through JSON: no audio in it, the two loaders only.
    loaders = [{**restore("base", short)[0], "id": "load_base"}, {**restore("small", short)[0], "id": "load_small"}]
    return {"loaders": loaders, "base": restore("base", short), "small": restore("small", short), "base_seed2": restore("base", short, seed=4),
            "base_steps4": restore("base", short, steps=4), "long": restore("small", long)}


def dry(header: dict):
    from graft_core_dev.tiny.dry import DryReport, dry_load

    from graft_restore.overtone import loaders, network

    shapes = {k: tuple(v.shape) for k, v in header.items()}
    if not loaders.is_overtone(shapes):
        return DryReport(error="not an Overtone model")
    return dry_load(header, lambda s: network.build(loaders.config_from_shapes(shapes)))
