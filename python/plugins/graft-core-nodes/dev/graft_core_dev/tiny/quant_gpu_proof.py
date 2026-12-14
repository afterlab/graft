"""GPU part of the Q1 done-check, run by the a3 batch runner (class S, under the GPU lock):
`python -m graft_core_dev.tiny.quant_gpu_proof [--block PREFIX] FILE [FILE ...]`.

For each safetensors file: three quantised layers (first, middle, last by name) dequantised on the GPU and on the CPU
(fp32), max abs and relative error recorded; with comfy-kitchen importable offline, its eager dequant of the same layers
is compared too. With `--block`, every quantised linear under that prefix of the first file runs as a QuantLinear on the
GPU (bf16, ConvRot input rotation) against F.linear with its CPU fp32 dense weight: relative error must be ≤ 1e-2.
Only the named layers are read from the file (no full state dict).
"""

from __future__ import annotations

import argparse
import sys

import torch
import torch.nn.functional as F


def _layers(path: str, prefix: str | None = None):
    from safetensors import safe_open

    from graft_core.components.quant import build_weight, detect_scheme, layer_components, read_layer_configs
    from graft_core.components.quant.detect import quantization_layers
    from graft_core.components.quant.formats import WEIGHT_CLASSES
    from graft_core.loading.state_dict import read_header

    header, meta = read_header(path)
    configs = read_layer_configs(path)[0]
    specs = {k: s for k, s in detect_scheme(header, meta, configs=configs).items() if s.fmt in WEIGHT_CLASSES}
    keys = sorted(specs)
    if prefix is not None:
        keys = [k for k in keys if k.startswith(prefix)]
    else:
        keys = sorted({keys[0], keys[len(keys) // 2], keys[-1]})
    qmeta = quantization_layers(meta)
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in keys:
            layer = key.rpartition(".")[0]
            tensors = {s: f.get_tensor(n) for s, n in layer_components(header, key).items()}
            yield key, build_weight(specs[key], tensors, configs.get(layer) or qmeta.get(layer) or {})


def _oracle(w) -> torch.Tensor | None:
    """comfy-kitchen's eager dequant (Apache-2.0) of the same buffers, when the package is importable (offline env)."""
    try:
        from comfy_kitchen.backends.eager import quantization as ckq
        from comfy_kitchen.backends.eager import w4a8_int8 as ckw
    except ImportError:
        return None
    fmt, n, k = w.spec.fmt, *w.shape
    if fmt == "nvfp4":
        d = ckq.dequantize_nvfp4(w.weight.view(torch.uint8), w.weight_scale_2.float(), w.weight_scale, torch.float32, w.hi_first)
        d = d[:n, :k]
        pqs = getattr(w, "pre_quant_scale", None)
        return d if pqs is None else d * pqs.float()[:k]
    if fmt == "mxfp8":
        return ckq.dequantize_mxfp8(w.weight, w.weight_scale, torch.float32)[:n, :k]
    if fmt.startswith("w") and fmt.endswith("a8"):
        return ckw.dequantize_w4a8_int8_weight(w.weight, w.weight_s_rel, w.weight_s_channel, getattr(w, "weight_codebook", None),
                                               getattr(w, "weight_correction", None), w.group_size, w.convrot or 256,
                                               torch.float32)
    return None


def dequant(paths: list[str]) -> bool:
    ok = True
    for path in paths:
        for key, w in _layers(path):
            cpu = w.dense(torch.float32)
            gpu = w.to("cuda").dense(torch.float32).cpu()
            diff = float((gpu - cpu).abs().max())
            rel = float((gpu - cpu).norm() / cpu.norm())
            good = rel <= 1e-5
            line = f"{path.rsplit('/', 1)[-1]} {key} {w.spec.fmt} {tuple(w.shape)}: GPU vs CPU max abs {diff:.2e}, rel {rel:.2e}"
            ref = _oracle(w)
            if ref is not None:
                orel = float((cpu - ref.float().cpu()).norm() / ref.float().cpu().norm())
                good &= orel <= 1e-3
                line += f"; vs comfy-kitchen eager rel {orel:.2e}, max abs {float((cpu - ref.float().cpu()).abs().max()):.2e}"
            ok &= good
            print(f"{line} {'OK' if good else 'FAIL'}")
    return ok


def block(path: str, prefix: str) -> bool:
    from graft_core.components.quant import QuantLinear

    ok = True
    gen = torch.Generator().manual_seed(0)
    for key, w in _layers(path, prefix):
        n, k = w.shape
        x = torch.randn(1, 1024, k, generator=gen)
        ref = F.linear(x, w.dense(torch.float32))
        lin = QuantLinear(k, n, False, w.to("cuda"), torch.bfloat16)
        out = lin(x.to("cuda", torch.bfloat16)).float().cpu()
        rel = float((out - ref).norm() / ref.norm())
        good = rel <= 1e-2
        ok &= good
        print(f"block {key} {w.spec.fmt}: QuantLinear bf16 GPU vs dense fp32 CPU rel {rel:.2e} {'OK' if good else 'FAIL'}")
        del lin
        torch.cuda.empty_cache()
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    return ok


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", default=None)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        print("no CUDA device")
        return 2
    with torch.no_grad():
        ok = dequant(args.files)
        if args.block:
            ok &= block(args.files[0], args.block)
    print("quant GPU proof:", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
