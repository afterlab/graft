"""TaoMate-RefVSR's release folder: the generator adapter, the paired latent upsampler and config.json, checked as one release.

The folder holds `adapter.safetensors` (the RAW generator LoRA), `upsampler.safetensors` and `config.json` (model_type
`taomate_refvsr`, the base variant Ref2VA, the LoRA rank and alpha, the file names). Both weight files carry the release's tag
in their metadata (`release`, "1550-raw" for the public files): a folder whose two files name different releases is refused,
since they are trained as a pair. The adapter becomes a LoRA patch on the Ref2VA model handle (`graft_core.loras`, side path on
GGUF and int8 weights); the upsampler is a model of its own (float32, the release's precision).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.toolkit.weights import LoadError, assign_weights, empty_module, open_state_dict, read_header
from graft_restore.taomate import lora_keys
from graft_restore.taomate.upsampler import LatentUpsampler, UpsamplerConfig, config_from

ARCH = "taomate_refvsr"
UPSAMPLER_LOADER = "graft_restore.taomate.upsampler"
MODEL_TYPE = "taomate_refvsr"
CONFIG, ADAPTER, UPSAMPLER = "config.json", "adapter.safetensors", "upsampler.safetensors"
_BYTES = {"F32": 4, "BF16": 2, "F16": 2}


def _config(root: Path, name: str) -> dict[str, Any]:
    path = root / CONFIG
    if not path.is_file():
        raise g.ModelLoadError(f"{name} has no {CONFIG}: pick the TaoMate-RefVSR folder (adapter, upsampler and config.json)")
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise g.ModelLoadError(f"{name}/{CONFIG}: {err}") from err
    if cfg.get("model_type") != MODEL_TYPE:
        raise g.ModelLoadError(f"{name}/{CONFIG} is a {cfg.get('model_type')!r} config, not TaoMate-RefVSR's ({MODEL_TYPE})")
    if str(cfg.get("base_variant", "")).lower() != "ref2va":
        raise g.Unsupported(f"{name} was trained on MiniMax H3 {cfg.get('base_variant')}; Graft runs TaoMate-RefVSR on Ref2VA only")
    for key in ("lora_rank", "lora_alpha"):
        if not isinstance(cfg.get(key), int) or cfg[key] <= 0:
            raise g.ModelLoadError(f"{name}/{CONFIG}: {key} must be a positive whole number, got {cfg.get(key)!r}")
    return cfg


def _file(root: Path, cfg: dict[str, Any], key: str, default: str, name: str) -> Path:
    rel = cfg.get(key) or default
    path = root / rel
    if not path.is_file():
        raise g.ModelLoadError(f"{name} has no {rel} (named by {CONFIG} {key})")
    return path


def describe(folder: g.ModelDirRef | str | Path) -> dict[str, Any]:
    """The adapter (a LoRA patch to make) and the upsampler's descriptor, after checking the folder is one release."""
    root = Path(getattr(folder, "path", folder))
    name = getattr(folder, "name", None) or root.name
    identity = getattr(folder, "sha256", None) or str(root)
    cfg = _config(root, name)
    apath = _file(root, cfg, "adapter_file", ADAPTER, name)
    upath = _file(root, cfg, "upsampler_file", UPSAMPLER, name)
    try:
        aheader, ameta = read_header(apath)
        uheader, umeta = read_header(upath)
    except (OSError, ValueError) as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    tags = {f: str((m or {}).get("release", "")) for f, m in ((apath.name, ameta), (upath.name, umeta))}
    if len(set(tags.values())) != 1 or not next(iter(tags.values())):
        raise g.ModelLoadError(f"{name}: the adapter and the upsampler are trained as a pair, but their files name releases "
                               + ", ".join(f"{f} {t or '(none)'}" for f, t in tags.items()))
    release = next(iter(tags.values()))
    report = lora_keys.check({k: tuple(t.shape) for k, t in aheader.items()}, int(cfg["lora_rank"]))
    if not report.ok:
        raise g.ModelLoadError(f"{name}/{apath.name}: {report.summary()}\n  " + "\n  ".join(report.problems[:12]))
    try:
        ucfg = config_from({k: tuple(t.shape) for k, t in uheader.items()})
    except ValueError as err:
        raise g.ModelLoadError(f"{name}/{upath.name}: {err}") from err
    nbytes = sum(torch.Size(t.shape).numel() * _BYTES.get(t.dtype, 4) for t in uheader.values())
    upsampler = {"loader": UPSAMPLER_LOADER, "key": f"{UPSAMPLER_LOADER}:{identity}", "arch": ARCH, "name": f"{name} upsampler",
                 "bytes": nbytes, "path": str(upath), "sha256": f"{identity}:upsampler", "dtype": "fp32", "config": ucfg.to_json()}
    adapter = {"path": str(apath), "sha256": f"{identity}:adapter", "name": f"{name}/{apath.name}", "rank": int(cfg["lora_rank"]),
               "alpha": int(cfg["lora_alpha"]), "modules": len(report.modules), "summary": report.summary()}
    defaults = {k: cfg[k] for k in ("default_steps", "default_sigma", "default_scale", "fps") if k in cfg}
    return {"name": name, "release": release, "adapter": adapter, "upsampler": upsampler, "defaults": defaults}


def load_upsampler_from(path: str | Path, cfg: UpsamplerConfig, name: str = "TaoMate-RefVSR upsampler") -> nn.Module:
    module = empty_module(lambda: LatentUpsampler(cfg))
    try:
        assign_weights(module, open_state_dict(path), device="cpu", dtype=torch.float32)
    except LoadError as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    return module.eval().requires_grad_(False)


@g.model_loader(UPSAMPLER_LOADER)
def load_upsampler(descriptor: dict[str, Any]) -> nn.Module:
    return load_upsampler_from(descriptor["path"], UpsamplerConfig.from_json(descriptor["config"]), descriptor.get("name", "TaoMate-RefVSR upsampler"))
