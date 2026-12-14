"""Weights of the identity adapters (InstantID, PuLID): reading their files and the attention-layer entries they give.

InstantID ships `ip-adapter.bin`, a torch pickle holding two plain state dicts (`image_proj`: the resampler from the face
embedding to 16 tokens; `ip_adapter`: `<n>.to_k_ip` / `<n>.to_v_ip` per cross-attention layer); it is read weights-only
(`torch.load(weights_only=True)`, no code runs) and its two dicts are flattened to `image_proj.*` / `ip_adapter.*`. PuLID
ships safetensors: SDXL `id_adapter.*` (the IDFormer) plus `id_adapter_attn_layers.<n>.id_to_k` / `id_to_v`; FLUX
`pulid_encoder.*` plus `pulid_ca.<i>.*`.

The cross-attention layers of the SDXL files are numbered as the IP-Adapter releases number the UNet's attention
processors (odd numbers: every `attn2`), so they become the same `IpLayers` entry the IP-Adapter path uses, loaded by
the sampler extension with the network.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_control.loaders.controlnet import file_hash, manager_key
from graft_control.loaders.ipadapter import DTYPES, IpLayers
from graft_core.loading.meta import LoadError, assign_weights, empty_module
from graft_core.loading.state_dict import open_state_dict, read_header

LAYERS_LOADER = "graft_control.identity_layers"
PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt")


def _flatten(raw: Mapping[str, Any], prefix: str = "") -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if isinstance(v, Mapping):
            out.update(_flatten(v, f"{prefix}{k}."))
        elif isinstance(v, torch.Tensor):
            out[f"{prefix}{k}"] = v
        else:
            raise g.ModelLoadError(f"{prefix}{k} is a {type(v).__name__}, not a tensor (not a plain state dict)")
    return out


def read_state(path: str | Path) -> dict[str, torch.Tensor]:
    """Every tensor of a safetensors file, or of a weights-only torch pickle (nested dicts flattened with dots)."""
    path = Path(path)
    if path.suffix.lower() not in PICKLE_SUFFIXES:
        return open_state_dict(path)
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception as exc:  # noqa: BLE001 - torch raises several types for a refused or damaged pickle
        raise g.ModelLoadError(f"{path.name} does not load weights-only ({type(exc).__name__}: {str(exc)[:160]}); only plain state "
                               "dicts are read") from exc
    if not isinstance(raw, Mapping):
        raise g.ModelLoadError(f"{path.name} does not hold a state dict")
    state = _flatten(raw)
    for wrap in ("state_dict.", "module."):
        if state and all(k.startswith(wrap) for k in state):
            state = {k[len(wrap):]: v for k, v in state.items()}
    return state


def shapes_of(path: str | Path) -> dict[str, tuple[int, ...]]:
    """Tensor shapes of a file: the safetensors header, or the pickle's tensors (memory-mapped, nothing copied)."""
    path = Path(path)
    if path.suffix.lower() in PICKLE_SUFFIXES:
        return {k: tuple(v.shape) for k, v in read_state(path).items()}
    header, _ = read_header(path)
    return {k: tuple(v.shape) for k, v in header.items()}


def layer_table(shapes: Mapping[str, tuple[int, ...]], prefix: str, k_name: str, v_name: str) -> list[list[int]]:
    """`[number, cross_dim, inner, 0]` per layer under `prefix` (`<prefix><n>.<k_name>.weight`), ascending numbers."""
    numbers = sorted({int(k[len(prefix):].split(".")[0]) for k in shapes if k.startswith(prefix) and k.endswith(f".{k_name}.weight")})
    table = []
    for n in numbers:
        inner, cross = shapes[f"{prefix}{n}.{k_name}.weight"]
        if tuple(shapes.get(f"{prefix}{n}.{v_name}.weight", ())) != (inner, cross):
            raise g.UserError(f"identity adapter layer {n}: the value projection does not match the key projection")
        table.append([n, cross, inner, 0])
    return table


def layers_descriptor(path: str | Path, *, sha256: str | None, family: str, arch: str, prefix: str, names: tuple[str, str],
                      table: list[list[int]], dtype: str, name: str) -> dict[str, Any]:
    """The model-manager descriptor of an identity adapter's cross-attention layers (an `IpLayers` entry)."""
    path = Path(path)
    if not table:
        raise g.UserError(f"{path.name} has no identity-adapter attention layers ({prefix}*)")
    identity = file_hash(path, sha256)
    return {"arch": arch, "name": name, "path": str(path), "file": {"sha256": identity, "path": str(path)}, "family": family,
            "loader": LAYERS_LOADER, "key": manager_key(identity, dtype, LAYERS_LOADER), "dtype": dtype, "prefix": prefix,
            "names": list(names), "token_dim": int(table[0][1]),
            "bytes": sum(2 * c * i for _, c, i, _ in table) * DTYPES[dtype].itemsize, "config": {"layers": table}}


def assign(module: torch.nn.Module, state: Mapping[str, torch.Tensor], dtype: str, what: str) -> torch.nn.Module:
    try:
        assign_weights(module, state, device="cpu", dtype=DTYPES[dtype])
    except LoadError as err:
        raise g.ModelLoadError(f"{what}: {err}") from err
    return module.eval().requires_grad_(False)


def sub_state(state: Mapping[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


@g.model_loader(LAYERS_LOADER)
def load_identity_layers(descriptor: dict[str, Any]) -> IpLayers:
    """An identity adapter's per-layer key/value projections as `IpLayers` (`to_k_ip` / `to_v_ip`) on the CPU."""
    module = empty_module(lambda: IpLayers(descriptor["config"]["layers"]))
    prefix, (kn, vn) = descriptor["prefix"], descriptor["names"]
    names = {}
    for i, n in enumerate(module.numbers):
        names[f"{prefix}{n}.{kn}"] = f"layers.{i}.to_k_ip"
        names[f"{prefix}{n}.{vn}"] = f"layers.{i}.to_v_ip"
    state = {}
    for key, tensor in read_state(descriptor["path"]).items():
        if not key.startswith(prefix):
            continue
        stem, _, leaf = key.rpartition(".")
        state[f"{names[stem]}.{leaf}" if stem in names else key] = tensor
    return assign(module, state, descriptor["dtype"], f"{descriptor.get('name', 'identity adapter')} (attention layers)")
