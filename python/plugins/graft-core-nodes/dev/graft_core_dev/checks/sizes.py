"""Sizes: the step each architecture declares is the one its family samples at, and a decoder's `crop_to` is the centre of
the whole picture, bit for bit (the first chain of the family with each decoder, with `crop_to` 6 and 4 pixels smaller)."""

from __future__ import annotations

import copy
import json

import torch
from graft_core.family.registry import find_family
from graft_core_dev.tiny import chain

DECODERS = {"VAEDecode": ("image",), "VAEDecodeAlpha": ("image", "alpha"), "VAEDecodeVideo": ("video",)}


def _declared(plugin) -> list[str]:
    problems = []
    for a in json.loads((plugin / "graft-plugin.json").read_text(encoding="utf-8"))["archs"]:
        latent, family = a.get("latent"), find_family(a["id"])
        if not latent or family is None or family.layout(a["id"]).kind == "audio":
            continue
        step, want = latent.get("size_step", latent["downscale"]), family.layout(a["id"]).pixel_multiple
        if step != want:
            problems.append(f"{a['id']}: the manifest says sides are multiples of {step}, the family's layout {want}")
    return problems


def _picture(value) -> torch.Tensor:
    return value.frames if hasattr(value, "frames") else value.tensor


def run(family, ctx) -> list[str]:
    problems = _declared(ctx["plugin"])
    host, chains, seen = chain.host_for(ctx["plugin"]), family.chains(ctx["files"]), set()
    for name, base in ctx["runs"].items():
        for at, step in enumerate(chains[name]):
            node = step["node"]
            if node not in DECODERS or node in seen:
                continue
            seen.add(node)
            whole = {port: _picture(base.outputs[f"{step['id']}.{port}"].value) for port in DECODERS[node]}
            h, w = next(iter(whole.values())).shape[1:3]
            steps = copy.deepcopy(chains[name][: at + 1])
            steps[-1]["inputs"]["crop_to"] = f"{w - 6}x{h - 4}"
            out = chain.run(host, steps).outputs
            for port, t in whole.items():
                got = _picture(out[f"{step['id']}.{port}"].value)
                if not torch.equal(got, t[:, 2 : h - 2, 3 : w - 3]):
                    problems.append(f"{name}: {node}.{port} with crop_to is {tuple(got.shape)}, not the centre of {tuple(t.shape)}")
    return problems
