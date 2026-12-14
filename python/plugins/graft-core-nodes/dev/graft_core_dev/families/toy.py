"""Harness file of the example toy denoiser (examples/plugins/toy-diffusion): the reference for family files.

A family file names its plugin folder and defines `write(root, seed)` (tiny files by role), `chains(files)` (named
run_node chains), and what `check_family` asserts: `SHAPES` per chain output, `EQUAL` / `DIFFERENT` output pairs
(LoRA strength 0 = no LoRA), `SPARSE` (what the scan must say about each written file), `dry(header)` for captured
headers, and `EXAMPLES` (graphs for `graft validate`).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

NAME = "toy"
PLUGIN = "examples/plugins/toy-diffusion"
EXAMPLES = ["examples/plugins/toy-diffusion/toy-basic.graft", "examples/plugins/toy-diffusion/toy-lora.graft",
            "examples/plugins/toy-diffusion/toy-quant.graft", "examples/plugins/toy-diffusion/toy-cancel.graft"]
DRY = ("model", "fp8")  # written files dry-loaded like captured headers
MODEL_FOLDER = "toy"  # the examples name their files toy/<file>: graft validate sees the tiny files there
SIZE = 64

SHAPES = {name: {"sample.image": (1, SIZE, SIZE, 3)} for name in ("base", "lora0", "lora1", "fp8", "gguf")}
EQUAL = [("base", "sample.image", "lora0", "sample.image")]
DIFFERENT = [("base", "sample.image", "lora1", "sample.image")]
# Toy files carry the plugin's own rules; until the scan applies plugin rules (--plugins) they must not be claimed by
# a built-in rule: the network is "unknown", the LoRA only the generic LoRA rule's (no arch).
SPARSE = {"model": {"kind": "unknown"}, "fp8": {"kind": "unknown"}, "lora": {"kind": "lora", "arch": "-"}}


def _make_weights(repo: Path):
    spec = importlib.util.spec_from_file_location("toy_make_weights", repo / PLUGIN / "tools" / "make_weights.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    """The toy plugin's own fixed weights (its make_weights tool) plus the tiny writers' fp8 and GGUF copies."""
    import torch

    from graft_core_dev.tiny import writers

    base, lora = _make_weights(repo).weights()
    files = {
        "model": writers.write_safetensors(root / "toy-denoiser.safetensors", base, dtype=torch.bfloat16),
        "fp8": writers.write_fp8(root / "toy-denoiser-fp8.safetensors", {k: v for k, v in base.items()}),
        "gguf": writers.write_gguf_q8_0(root / "toy-denoiser-Q8_0.gguf", base, arch="toydiff"),
        "lora": writers.write_safetensors(root / "toy-palette-lora.safetensors", lora, dtype=torch.float32),
    }
    return files


def _file(path: Path, kind: str) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": "toydiff"}


def _sample(model_from: str) -> dict:
    return {"id": "sample", "node": "ToySample", "inputs": {"model": {"$from": model_from}, "seed": 42, "steps": 6, "width": SIZE,
                                                             "height": SIZE}}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    load = lambda role: {"id": "load", "node": "LoadToyModel", "inputs": {"file": _file(files[role], "toy_denoiser")}}  # noqa: E731
    lora = lambda s: {"id": "lora", "node": "LoadToyLoRA", "inputs": {"model": {"$from": "load.model"},  # noqa: E731
                                                                      "lora": _file(files["lora"], "lora"), "strength": s}}
    return {
        "base": [load("model"), _sample("load.model")],
        "lora0": [load("model"), lora(0.0), _sample("lora.model")],
        "lora1": [load("model"), lora(1.0), _sample("lora.model")],
        "fp8": [load("fp8"), _sample("load.model")],
        "gguf": [load("gguf"), _sample("load.model")],
    }


def dry(header: dict):
    """The toy network on meta, sized from the header (hidden width from mix.in.weight)."""
    from graft_core_dev.tiny.dry import dry_load

    def build(shapes):
        import torch
        from example_toy.model import StoredLinear, ToyDenoiser

        mix = {n: StoredLinear(torch.empty(shapes[f"mix.{n}.weight"]), torch.empty(shapes[f"mix.{n}.bias"])) for n in ("in", "mid", "out")}
        return ToyDenoiser(torch.empty(shapes["smooth.weight"]), mix)

    def convert(shapes):  # the loader's key map: the smoothing kernel is a buffer named `smooth`
        return {("smooth" if k == "smooth.weight" else k): s for k, s in shapes.items()}

    return dry_load(header, build, convert)
