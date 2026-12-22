"""The FLiTo model folder (OzzyGT/flito_1step_diffusers, the diffusers conversion of Apple's flito_1step): each part's config.json
and safetensors file checked against the network, the descriptor, and the loader of the whole model.

Apple's own release (apple/FLiTo) is Lightning checkpoints (`flito_1step.ckpt` and the others): PyTorch pickles of the training
state, which Graft does not open; a folder holding them, or such a file, is refused with a sentence naming the folder Graft reads.
"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

import graft as g
import torch
import torch.nn as nn

from graft_3d.flito.gaussians import GaussianConfig, GaussianDecoder
from graft_3d.flito.image import AdapterConfig, ImageAdapter, dinov2
from graft_3d.flito.mesh import MeshConfig, MeshDecoder
from graft_3d.flito.occupancy import OccupancyConfig, OccupancyDecoder
from graft_3d.flito.transformer import Transformer, TransformerConfig
from graft_3d.flito.voxel import VoxelConfig, VoxelDecoder
from graft_3d.hunyuan3d.loaders import dino_rename
from graft_core.toolkit.weights import LoadError, assign_weights, empty_module, open_state_dict, read_header

ARCH = "flito"
LOADER = "graft_3d.flito"
FOLDER = "flito_1step_diffusers"
REPO = "OzzyGT/flito_1step_diffusers"
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
STORED = {"F32": "fp32", "BF16": "bf16"}
# Part -> (the class the folder's config names, its config, its network). The image encoder is transformers' DINOv2 with registers.
PARTS: dict[str, tuple[str, type | None, Any]] = {
    "image_encoder": ("Dinov2WithRegistersModel", None, None),
    "image_adapter": ("FLiToImageAdapter", AdapterConfig, ImageAdapter),
    "transformer": ("FLiToTransformerModel", TransformerConfig, Transformer),
    "voxel_decoder": ("FLiToVoxelDecoder", VoxelConfig, VoxelDecoder),
    "occupancy_decoder": ("FLiToOccupancyDecoder", OccupancyConfig, OccupancyDecoder),
    "gaussian_decoder": ("FLiToGaussianDecoder", GaussianConfig, GaussianDecoder),
    "mesh_voxel_decoder": ("FLiToVoxelDecoder", VoxelConfig, VoxelDecoder),
    "mesh_decoder": ("FLiToMeshDecoder", MeshConfig, MeshDecoder),
}
MESH_PARTS = ("mesh_voxel_decoder", "mesh_decoder")
SPLAT_PARTS = tuple(p for p in PARTS if p not in MESH_PARTS)
LIGHTNING = (f"{{name}} is Apple's Lightning checkpoint of FLiTo (a PyTorch pickle of the training state), which Graft does not open: "
             f"Graft reads FLiTo from the diffusers folder {FOLDER} ({REPO} on Hugging Face), which holds the same 1-step weights as "
             "safetensors")


def _config(cls: type, raw: dict[str, Any]) -> Any:
    names = {f.name for f in fields(cls)}
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items() if k in names})


class FLiTo(nn.Module):
    """All the parts of one FLiTo folder (the mesh decoders only when the folder has them)."""

    def __init__(self, configs: dict[str, dict[str, Any]]):
        super().__init__()
        for part, raw in configs.items():
            _, cfg_cls, net = PARTS[part]
            self.add_module(part, dinov2(raw) if cfg_cls is None else net(_config(cfg_cls, raw)))

    @property
    def has_mesh(self) -> bool:
        return all(hasattr(self, p) for p in MESH_PARTS)


def _weights(folder: Path, part: str) -> Path:
    files = sorted((folder / part).glob("*.safetensors"))
    if len(files) != 1:
        raise g.ModelLoadError(f"{folder.name}: expected one .safetensors file in {part}/, found {len(files)}")
    return files[0]


def _read_config(folder: Path, part: str) -> dict[str, Any]:
    path = folder / part / "config.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise g.ModelLoadError(f"{folder.name}: no readable {part}/config.json ({err})") from err
    want = PARTS[part][0]
    got = (raw.get("architectures") or [None])[0] if part == "image_encoder" else raw.get("_class_name")
    if got != want:
        raise g.ModelLoadError(f"{folder.name}: {part}/config.json names {got!r}, a FLiTo folder has {want!r} there")
    return raw


def refuse_lightning(path: Path) -> None:
    """Refuse Apple's .ckpt files, given as a file or as a folder of them, with the sentence naming the folder Graft reads."""
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".ckpt":
        raise g.ModelLoadError(LIGHTNING.format(name=path.name))
    if path.is_dir() and not (path / "transformer").is_dir():
        ckpts = sorted(path.glob("*.ckpt"))
        if ckpts:
            raise g.ModelLoadError(LIGHTNING.format(name=f"{path.name}/{ckpts[0].name}"))


def describe(ref: g.ModelDirRef | Path, dtype: str = "auto") -> dict[str, Any]:
    """The descriptor of a FLiTo folder (configs and headers only; nothing is loaded): every part's keys and shapes are checked against
    the network its config builds."""
    folder = Path(ref.path if hasattr(ref, "path") else ref)
    refuse_lightning(folder)
    if not folder.is_dir():
        raise g.ModelLoadError(f"{folder.name} is not a FLiTo model folder: Graft reads FLiTo from the diffusers folder {FOLDER} ({REPO})")
    missing = [p for p in SPLAT_PARTS if not (folder / p).is_dir()]
    if missing:
        raise g.ModelLoadError(f"{folder.name} is not a FLiTo folder: it has no {', '.join(m + '/' for m in missing)} "
                               f"(the folder {FOLDER} from {REPO} has every part)")
    parts = [p for p in PARTS if p in SPLAT_PARTS or (folder / p).is_dir()]
    if any(p in parts for p in MESH_PARTS) and not all(p in parts for p in MESH_PARTS):
        raise g.ModelLoadError(f"{folder.name}: the mesh needs both mesh_voxel_decoder/ and mesh_decoder/; only one is there")
    configs, files, stored = {}, {}, set()
    for part in parts:
        configs[part] = _read_config(folder, part)
        files[part] = _weights(folder, part)
    expected = empty_module(lambda: FLiTo(configs)).state_dict()
    nbytes = 0
    for part in parts:
        header, _ = read_header(files[part])
        want = {k[len(part) + 1:]: tuple(v.shape) for k, v in expected.items() if k.startswith(part + ".")}
        if part == "image_encoder":  # saved by transformers 4.x (attention.attention.query, ...); the module may name them otherwise
            header = dino_rename(header, set(want))
        got = {k: tuple(v.shape) for k, v in header.items()}
        lost, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
        wrong = sorted(k for k in set(want) & set(got) if want[k] != got[k])
        if lost or extra or wrong:
            said = [f"{len(lost)} weights missing" + (f" ({', '.join(lost[:3])}...)" if lost else ""),
                    f"{len(extra)} not FLiTo's" + (f" ({', '.join(extra[:3])}...)" if extra else "")]
            if wrong:
                said.append(f"{len(wrong)} of another shape ({wrong[0]}: {got[wrong[0]]}, the config gives {want[wrong[0]]})")
            raise g.ModelLoadError(f"{folder.name}: {part} is not the FLiTo network its config.json describes: {'; '.join(said)}")
        kinds = {v.dtype for v in header.values()}
        if not kinds <= set(STORED):
            raise g.ModelLoadError(f"{folder.name}: {part} is stored as {', '.join(sorted(kinds))}; Graft reads FLiTo stored as fp32 or bf16")
        stored |= {STORED[k] for k in kinds}
        nbytes += sum(torch.Size(t.shape).numel() for t in header.values())
    if dtype == "auto":
        dtype = "bf16" if torch.cuda.is_available() else "fp32"
    if dtype not in DTYPES:
        raise g.UserError(f"dtype must be auto or one of {list(DTYPES)}, got {dtype!r}")
    identity = getattr(ref, "sha256", None) or str(folder)
    return {"loader": LOADER, "key": f"{LOADER}:{identity}:{dtype}", "arch": ARCH, "name": getattr(ref, "name", None) or folder.name,
            "bytes": nbytes * DTYPES[dtype].itemsize, "path": str(folder), "sha256": identity, "dtype": dtype, "stored": sorted(stored),
            "mesh": all(p in parts for p in MESH_PARTS), "files": {p: str(f) for p, f in files.items()}, "configs": configs}


@g.model_loader(LOADER)
def load_flito(descriptor: dict[str, Any]) -> nn.Module:
    dtype = DTYPES[descriptor["dtype"]]
    module = empty_module(lambda: FLiTo(descriptor["configs"]))
    for part, path in descriptor["files"].items():
        state = open_state_dict(path)
        if part == "image_encoder":
            state = dino_rename(state, set(module.image_encoder.state_dict().keys()))
        try:
            assign_weights(getattr(module, part), state, device="cpu", dtype=dtype)
        except LoadError as err:
            raise g.ModelLoadError(f"{descriptor.get('name', 'FLiTo')}: {part}: {err}") from err
        if part == "transformer":
            # The stored time frequencies stay float32 (the generator is trained on these exact values).
            for i, emb in enumerate(module.transformer.time_embed):
                emb.freqs = state[f"time_embed.{i}.freqs"].float().clone()
    return module.eval().requires_grad_(False)
