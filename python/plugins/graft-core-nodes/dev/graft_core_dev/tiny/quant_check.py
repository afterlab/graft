"""Quant round trip on CPU (models-plan Q1 done-check): `python -m graft_core_dev.tiny.quant_check [header files...]`.

1. Round trip writer -> `read_quant_state` -> `load_quantized` for every built-in format on a 4-layer MLP with an
   embedding: per-layer relative error of the dense weight vs the original, the forward's relative error, both within
   the format's bound; each tiny file's header is also detected without its config bytes (header dry load).
2. Rotation identity x_rot·W_rotᵀ = x·Wᵀ (g = 256 and 1024).
3. Scaled vs unscaled fp8 re-type error on small-magnitude weights (`retype_linears`).
4. Seeded stochastic rounding: same key -> identical bytes, another key -> different bytes, unbiased mean.
5. LoRA interop: a QuantLinear is never mergeable; its stand-in weight dequantises to the dense weight.
6. Every safetensors file named on the command line: per-layer formats from its header and configs, zero unknown tensors.
Prints one line per item and exits non-zero when a bound is missed.
"""

from __future__ import annotations

import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch
from torch import nn

from graft_core_dev.tiny.writers import seeded, write_quantized

# format -> (writer options, bound on the relative error of each dense weight)
FORMATS = {
    "int8": ({}, 0.02),
    "int8_convrot": ({"convrot": 256}, 0.02),
    "fp8_scaled": ({}, 0.05),
    "fp8_legacy": ({}, 0.05),
    "fp8_metadata": ({"style": "metadata"}, 0.05),
    "w4a8": ({}, 0.15),
    "w6a8": ({}, 0.05),
    "nvfp4": ({}, 0.15),
    "mxfp8": ({}, 0.05),
    "convrot_w4a4": ({}, 0.2),
}
DIMS = (256, 512, 1024, 512, 256)


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(64, DIMS[0])
        self.layers = nn.ModuleList(nn.Linear(DIMS[i], DIMS[i + 1]) for i in range(4))

    def forward(self, ids):
        x = self.embed(ids)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < 3:
                x = torch.nn.functional.gelu(x)
        return x


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def round_trip(work: Path) -> list[str]:
    from graft_core.components.quant import detect_scheme, read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.loading.meta import empty_module
    from graft_core.loading.state_dict import read_header

    shapes = {f"layers.{i}.weight": (DIMS[i + 1], DIMS[i]) for i in range(4)}
    shapes.update({f"layers.{i}.bias": (DIMS[i + 1],) for i in range(4)})
    shapes["embed.weight"] = (64, DIMS[0])
    dense = seeded(shapes, 7, scale=0.05)
    ref = Mlp()
    ref.load_state_dict(dense)
    ids = torch.randint(0, 64, (2, 9), generator=torch.Generator().manual_seed(3))
    want = ref(ids)
    bad = []
    for label, (opts, bound) in FORMATS.items():
        fmt = {"int8_convrot": "int8", "fp8_metadata": "fp8_scaled"}.get(label, label)
        path = write_quantized(work / f"{label}.safetensors", dense, fmt, rest=torch.float32, **opts)
        header, meta = read_header(path)
        dry = Counter(s.fmt for s in detect_scheme(header, meta).values())
        state = read_quant_state(path)
        model = empty_module(Mlp)
        report = load_quantized(model, state, device="cpu", compute_dtype=torch.float32)
        errs = [_rel(model.layers[i].qweight.dense(torch.float32), dense[f"layers.{i}.weight"]) for i in range(4)]
        emb = _rel(model.embed(torch.arange(64)), dense["embed.weight"])
        out = _rel(model(ids), want)
        worst = max(errs + [emb])
        ok = worst <= bound and out <= 2 * bound
        fmts = dict(report.storage)
        print(f"round trip {label:13s} max weight rel err {worst:.4f} (bound {bound}), embedding {emb:.4f}, forward {out:.4f}; "
              f"loaded {fmts}; header-only detection {dict(dry)}; embedding host={model.embed.host} {'OK' if ok else 'FAIL'}")
        if not ok:
            bad.append(label)
    return bad


def rotation() -> list[str]:
    from graft_core.components.quant import hadamard, rotate

    bad = []
    gen = torch.Generator().manual_seed(1)
    for g in (256, 1024):
        h = hadamard(g, dtype=torch.float64)
        orth = float((h @ h - torch.eye(g, dtype=torch.float64)).abs().max())
        x = torch.randn(4, 2 * g, generator=gen, dtype=torch.float64)
        w = torch.randn(8, 2 * g, generator=gen, dtype=torch.float64)
        err = _rel(rotate(x, g) @ rotate(w, g).T, x @ w.T)
        ok = err <= 1e-5 and orth <= 1e-9
        print(f"rotation g={g}: H·H = I to {orth:.1e}, x_rot·W_rotᵀ vs x·Wᵀ rel err {err:.1e} {'OK' if ok else 'FAIL'}")
        if not ok:
            bad.append(f"rotation {g}")
    return bad


def scaled_vs_unscaled() -> list[str]:
    from graft_core.loading.quant import retype_linears

    net = nn.Sequential(nn.Linear(256, 256))
    w = torch.randn(256, 256, generator=torch.Generator().manual_seed(5)) * 2e-3  # near the e4m3 subnormal range
    plain = _rel(w.to(torch.float8_e4m3fn).float(), w)
    scaled = _rel(retype_linears(net, {"0.weight": w}, torch.float8_e4m3fn)["0.weight"].dense(torch.float32), w)
    ok = scaled < plain
    print(f"fp8 re-type of weights with std 2e-3: unscaled rel err {plain:.4f}, scaled {scaled:.4f} {'OK' if ok else 'FAIL'}")
    return [] if ok else ["scaled fp8"]


def seeded_rounding() -> list[str]:
    from graft_core.components.quant import stochastic_downcast

    x = torch.full((1 << 20,), 1.01)
    a = stochastic_downcast(x, torch.float8_e4m3fn, key="blocks.0.attn.qkv.weight", slice_elems=1 << 18)
    b = stochastic_downcast(x, torch.float8_e4m3fn, key="blocks.0.attn.qkv.weight", slice_elems=1 << 18)
    c = stochastic_downcast(x, torch.float8_e4m3fn, key="blocks.1.attn.qkv.weight", slice_elems=1 << 18)
    same = torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    differ = not torch.equal(a.view(torch.uint8), c.view(torch.uint8))
    mean = float(a.float().mean())
    nearest = float(x.to(torch.float8_e4m3fn).float().mean())
    sub = torch.full((1 << 16,), 3e-3)  # below the e4m3 normal range (2^-6)
    sub_mean = float(stochastic_downcast(sub, torch.float8_e4m3fn, seed=9).float().mean())
    ok = same and differ and abs(mean - 1.01) < 2e-3 and abs(sub_mean - 3e-3) < 1e-4
    print(f"seeded rounding: same key identical {same}, other key differs {differ}, mean of 1.01 -> {mean:.4f} "
          f"(nearest {nearest:.4f}), subnormal mean of 3e-3 -> {sub_mean:.5f} {'OK' if ok else 'FAIL'}")
    return [] if ok else ["seeded rounding"]


def lora_interop() -> list[str]:
    from graft_core.components.quant import QuantLinear, QuantSpec
    from graft_core.components.quant.formats import Int8Weight
    from graft_core.loras.apply import mergeable, plain_weight

    w = torch.randn(64, 256)
    q = Int8Weight(QuantSpec("int8_convrot", convrot=256), (64, 256), Int8Weight.quantize(w, convrot=256))
    lin = QuantLinear(256, 64, False, q, torch.bfloat16)
    err = _rel(plain_weight(lin), q.dense(torch.float32))
    ok = not mergeable(lin) and err == 0.0 and tuple(lin.weight.shape) == (64, 256)
    print(f"LoRA interop: mergeable {mergeable(lin)}, stand-in shape {tuple(lin.weight.shape)}, plain_weight == dense {err == 0.0} "
          f"{'OK' if ok else 'FAIL'}")
    return [] if ok else ["lora interop"]


def real_headers(paths: list[str]) -> list[str]:
    from graft_core.components.quant import detect_scheme, read_layer_configs
    from graft_core.components.quant.detect import SKIPPED_SUFFIXES
    from graft_core.components.quant.spec import UnsupportedFormat
    from graft_core.loading.state_dict import read_header

    bad = []
    for p in paths:
        header, meta = read_header(p)
        try:
            configs = read_layer_configs(p)[0] if any(k.endswith(SKIPPED_SUFFIXES) for k in header) else {}
            specs = detect_scheme(header, meta, configs=configs)
        except UnsupportedFormat as err:
            print(f"header {Path(p).name}: FAIL {err}")
            bad.append(Path(p).name)
            continue
        counts = Counter(s.fmt for s in specs.values())
        flags = Counter(f"{s.source}" for s in specs.values() if s.bits)
        print(f"header {Path(p).name}: {len(header)} tensors -> {dict(sorted(counts.items()))}; quant sources {dict(flags)} OK")
    return bad


@torch.no_grad()
def main(argv: list[str]) -> int:
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory(prefix="graft-quant-") as tmp:
        bad = round_trip(Path(tmp))
    bad += rotation() + scaled_vs_unscaled() + seeded_rounding() + lora_interop() + real_headers(argv)
    print("quant check:", "OK" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
