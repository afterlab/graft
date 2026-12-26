"""The Apple Sharp release checkpoint (`sharp_2572gikvuh.pt`): read weights-only, its keys checked against the network, the model loader.

The release ships one PyTorch pickle, a flat state dict of float32 tensors. It is opened only with torch's weights-only unpickler
(`torch.load(weights_only=True)`, as ml-sharp's own predict.py does): tensors and plain containers, no code runs; a file that needs
more is refused. The network's sizes come from the shapes; its keys must be the network's exactly, apart from the depth alignment
network and the two ViT classification heads, which inference never runs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import graft as g
import torch
import torch.nn as nn

from graft_3d.sharp.network import Sharp, SharpConfig
from graft_core.toolkit.descriptors import file_identity
from graft_core.toolkit.weights import LoadError, assign_weights, empty_module

ARCH = "sharp"
LOADER = "graft_3d.sharp"
PICKLE_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin")
# In the release's file, never used for a picture.
UNUSED = ("depth_alignment.scale_map_estimator.", "monodepth_model.monodepth_predictor.encoder.patch_encoder.head.",
          "monodepth_model.monodepth_predictor.encoder.image_encoder.head.")
_ENC = "monodepth_model.monodepth_predictor.encoder."
_VIT = _ENC + "patch_encoder."


def read_state(path: Path) -> dict[str, torch.Tensor]:
    """The checkpoint's tensors (memory-mapped). Only torch's weights-only unpickler opens it."""
    path = Path(path)
    if path.suffix.lower() not in PICKLE_SUFFIXES:
        raise g.ModelLoadError(f"{path.name} is not the Sharp release checkpoint: Graft reads Sharp from the release's .pt file "
                               "(sharp_2572gikvuh.pt)")
    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    except Exception as err:  # noqa: BLE001 - any refusal of the weights-only unpickler (or a damaged file) is a load error
        raise g.ModelLoadError(f"{path.name} is refused: it is not a checkpoint of weights alone, which is all Graft opens "
                               f"(torch's weights-only reader said: {str(err).splitlines()[0] if str(err) else type(err).__name__})") from err
    if not isinstance(obj, dict) or not obj or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in obj.items()):
        raise g.ModelLoadError(f"{path.name} is not the Sharp release checkpoint: it holds no flat state dict of tensors")
    return obj


def _shape(state: dict[str, Any], key: str) -> tuple[int, ...]:
    if key not in state:
        raise g.ModelLoadError(f"not an Apple Sharp checkpoint: it has no {key}")
    return tuple(state[key].shape)


def config_of(state: dict[str, Any]) -> SharpConfig:
    """The network's sizes from the shapes: the ViT (width, depth, patch, input side; heads of 64 channels, the hooks at the ends of
    its four quarters, as in DINOv2-L), the encoder, decoder and head widths."""
    dim = _shape(state, _VIT + "cls_token")[-1]
    patch = _shape(state, _VIT + "patch_embed.proj.weight")[-1]
    tokens = _shape(state, _VIT + "pos_embed")[1] - 1
    depth = 1 + max((int(m.group(1)) for k in state if (m := re.match(re.escape(_VIT) + r"blocks\.(\d+)\.", k))), default=-1)
    grid = round(tokens**0.5)
    if depth < 4 or grid * grid != tokens or dim % 64:
        raise g.ModelLoadError("not an Apple Sharp checkpoint: its ViT is not a square-patch DINOv2 encoder of 4 or more blocks")
    return SharpConfig(
        embed_dim=dim, depth=depth, num_heads=dim // 64, patch_size=patch, vit_size=grid * patch,
        hooks=tuple(depth * (i + 1) // 4 - 1 for i in range(4)),  # type: ignore[arg-type]
        encoder_dims=tuple(_shape(state, _ENC + f"{k}.0.weight")[0] for k in ("upsample_latent1", "upsample0", "upsample1", "upsample2")),  # type: ignore[arg-type]
        mono_dim=_shape(state, _ENC + "upsample_latent0.1.weight")[1],
        gauss_dim=_shape(state, "feature_model.image_encoder.conv.weight")[0],
        gauss_out=_shape(state, "feature_model.texture_head.3.weight")[0],
        layers=_shape(state, "monodepth_model.monodepth_predictor.head.4.weight")[0],
    )


def check_keys(state: dict[str, Any], cfg: SharpConfig) -> None:
    """The file's keys must be the network's (apart from UNUSED); the first differences are named."""
    expected = set(empty_module(lambda: Sharp(cfg)).state_dict().keys())
    got = {k for k in state if not k.startswith(UNUSED)}
    missing, extra = sorted(expected - got), sorted(got - expected)
    if missing or extra:
        said = [f"{len(missing)} weights missing" + (f" ({', '.join(missing[:3])}...)" if missing else ""),
                f"{len(extra)} not Sharp's" + (f" ({', '.join(extra[:3])}...)" if extra else "")]
        raise g.ModelLoadError(f"not the Apple Sharp release checkpoint: {'; '.join(said)}")


def describe(path: Path, *, ref: g.ModelFileRef | None = None) -> dict[str, Any]:
    """The descriptor of a Sharp checkpoint: its config, after the keys were checked (the tensors are memory-mapped, not read)."""
    path = Path(path)
    state = read_state(path)
    cfg = config_of(state)
    check_keys(state, cfg)
    identity = file_identity(ref, path) if ref is not None else str(path)
    nbytes = sum(v.numel() for k, v in state.items() if not k.startswith(UNUSED)) * 4
    return {"loader": LOADER, "key": f"{LOADER}:{identity}:fp32", "arch": ARCH, "name": (ref.name if ref else None) or path.name,
            "bytes": nbytes, "path": str(path), "sha256": identity, "dtype": "fp32", "config": cfg.to_json()}


@g.model_loader(LOADER)
def load_sharp(descriptor: dict[str, Any]) -> nn.Module:
    module = empty_module(lambda: Sharp(SharpConfig.from_json(descriptor["config"])))
    try:
        assign_weights(module, read_state(Path(descriptor["path"])), device="cpu", dtype=torch.float32, ignore_unexpected=UNUSED)
    except LoadError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'Sharp')}: {err}") from err
    return module.eval().requires_grad_(False)
