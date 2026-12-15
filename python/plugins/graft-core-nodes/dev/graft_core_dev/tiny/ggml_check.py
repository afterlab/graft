"""GGML decoders on CPU (models-plan Q3 done-check): `python -m graft_core_dev.tiny.ggml_check [gguf files...]`.

1. Every decoder of `components.quant.ggml` against gguf-py's numpy decoder on random blocks (bit-exact; the bf16 cast is then exact too).
2. diffusers' GGUF path (`GGUFParameter` + `dequantize_gguf_tensor`, as its linear calls it) and `loading.gguf.dequantize` give the
   same values for the types diffusers never had (IQ, TQ, MXFP4, NVFP4).
3. A GGUF file with no `general.*` metadata and a 5-D F32 tensor: header table, `open_gguf`, dequantisation of an IQ tensor.
4. Each GGUF file named on the command line (default: the first four GGUFs under GRAFT_MODEL_DIRS, when present): the smallest tensor of every
   quantised type, decoded from the file mapping, equals gguf-py.
5. The chunked decode equals the whole decode bit for bit (float32 and bf16) and `GGUFLinear` computes with the reference weight.
`--gpu` repeats item 4 on the GPU and bounds the chunked decode's GPU temporaries on a FLUX.2-dev-sized Q3_K weight (the batch
runner's class S run). Prints one line per item and exits non-zero on a mismatch.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np
import torch

from graft_core.components.quant import ggml
from graft_core.loading.gguf import dequantize, open_gguf, read_gguf_header

FAILED = 0


def check(ok: bool, text: str) -> None:
    global FAILED
    print(("ok   " if ok else "FAIL ") + text)
    FAILED += 0 if ok else 1


def same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def random_blocks(kind: gguf.GGMLQuantizationType, n_blocks: int, seed: int) -> np.ndarray:
    block, size = gguf.GGML_QUANT_SIZES[kind]
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(n_blocks, size), dtype=np.uint8)


def decoders_section() -> None:
    print("1. decoders vs gguf-py")
    for name in ggml.DEQUANTIZERS:
        kind = gguf.GGMLQuantizationType[name]
        raw = random_blocks(kind, 96, seed=hash(name) & 0xFFFF)
        want = gguf.quants.dequantize(raw, kind)  # [96, block]
        got = ggml.dequantize_blocks(name, torch.from_numpy(raw)).numpy()
        finite = float(np.isfinite(want).mean())
        check(same(got, want) and finite > 0.5, f"{name:8s} {raw.shape[0]} blocks x {gguf.GGML_QUANT_SIZES[kind][0]}: bit-exact, {finite:.0%} finite")


def diffusers_section() -> None:
    print("2. diffusers linear path and loading.gguf.dequantize")
    from diffusers.quantizers.gguf.utils import GGUFParameter, dequantize_gguf_tensor

    ggml.register_with_diffusers()
    for name in ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "TQ1_0", "TQ2_0", "MXFP4", "NVFP4", "Q8_0", "Q4_K"):
        kind = gguf.GGMLQuantizationType[name]
        block, size = gguf.GGML_QUANT_SIZES[kind]
        raw = random_blocks(kind, 8, seed=7).reshape(2, -1)  # two rows of four blocks
        want = gguf.quants.dequantize(raw, kind)
        param = GGUFParameter(torch.from_numpy(raw), quant_type=kind)
        via = dequantize_gguf_tensor(param).numpy()
        plain = dequantize(param, torch.float32).numpy()
        ok = same(via, want) and same(plain, want) and via.shape == (2, 4 * block)
        check(ok, f"{name:8s} GGUFParameter {tuple(raw.shape)} -> {via.shape}")


def file_section(tmp: Path) -> None:
    print("3. no general.* metadata, 5-D tensor")
    path = tmp / "bare.gguf"
    kind = gguf.GGMLQuantizationType.IQ2_XS
    raw = random_blocks(kind, 6, seed=3).reshape(3, -1)
    patch = np.arange(2 * 3 * 4 * 5 * 6, dtype=np.float32).reshape(2, 3, 4, 5, 6)
    writer = gguf.GGUFWriter(str(path), "unused")
    for shard in writer.kv_data:  # the writer adds general.architecture itself; a bare file has none
        shard.pop("general.architecture", None)
    writer.add_tensor("blk.0.attn.weight", raw, raw_dtype=kind)
    writer.add_tensor("patch_embedding.weight", patch)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    table, meta = read_gguf_header(path)
    check(not any(k.startswith("general.") for k in meta) and table["patch_embedding.weight"] == ("F32", (2, 3, 4, 5, 6))
          and table["blk.0.attn.weight"] == ("IQ2_XS", (3, 256 * 2)), f"header {dict(table)} meta keys {sorted(meta)}")
    state = open_gguf(path)
    want = gguf.quants.dequantize(raw, kind)
    check(torch.equal(state["patch_embedding.weight"], torch.from_numpy(patch)) and same(dequantize(state["blk.0.attn.weight"], torch.float32).numpy(), want),
          "5-D F32 kept, IQ2_XS decoded equal to the reference")


def chunk_section(gpu: bool = False) -> None:
    """The chunked decode (`ggml.dequantize_tensor`, what `GGUFLinear` and `loading.gguf.dequantize` call) equals the whole
    decode bit for bit, in float32 and after the bf16 cast, for chunk sizes that split blocks unevenly; with --gpu, a Q3_K
    weight of a FLUX.2 dev single block's fused projection (6144 x 55296) is decoded into bf16 with a peak of at most the
    output plus `ggml.working_bytes()` (the bound the weight streamer's plan reserves)."""
    print("5. chunked decode" + (" (and its GPU memory bound)" if gpu else ""))
    from graft_core.components.quant.gguf_linear import GGUFLinear
    from diffusers.quantizers.gguf.utils import GGUFParameter

    for name in ggml.DEQUANTIZERS:
        kind = gguf.GGMLQuantizationType[name]
        block, size = gguf.GGML_QUANT_SIZES[kind]
        raw = torch.from_numpy(random_blocks(kind, 37, seed=11))
        whole = ggml.dequantize_blocks(name, raw)
        ok = True
        for chunk in (block, 3 * block, 5 * block + 1, 1 << 22):
            got = ggml.dequantize_tensor(raw, name, block, size, (37, block), torch.float32, chunk=chunk)
            ok &= torch.equal(got, whole) or bool(torch.equal(got.isnan(), whole.isnan()) and torch.equal(got.nan_to_num(), whole.nan_to_num()))
            got16 = ggml.dequantize_tensor(raw, name, block, size, (37, block), torch.bfloat16, chunk=chunk)
            ok &= torch.equal(got16.view(torch.int16), whole.to(torch.bfloat16).view(torch.int16))
        check(ok, f"{name:8s} chunked decode = whole decode (float32 and bf16, 4 chunk sizes)")
    kind = gguf.GGMLQuantizationType.Q4_K
    raw = random_blocks(kind, 12, seed=5).reshape(3, -1)  # 3 rows of 4 blocks: a [3, 1024] weight
    lin = GGUFLinear(1024, 3, False, compute_dtype=torch.float32, device="meta")
    lin.weight = GGUFParameter(torch.from_numpy(raw), quant_type=kind)
    x = torch.randn(2, 1024, generator=torch.Generator().manual_seed(0))
    want = x @ torch.from_numpy(gguf.quants.dequantize(raw, kind)).T
    check(torch.allclose(lin(x), want, rtol=1e-5, atol=1e-4) and lin.scratch_bytes() == 3 * 1024 * 4 + ggml.working_bytes(),
          f"GGUFLinear forward equals the reference weight; scratch_bytes {lin.scratch_bytes()}")
    if not gpu:
        return
    kind = gguf.GGMLQuantizationType.Q3_K
    block, size = gguf.GGML_QUANT_SIZES[kind]
    n, k = 55296, 6144
    raw = torch.randint(0, 256, (n, k // block * size), dtype=torch.uint8, generator=torch.Generator().manual_seed(1)).cuda()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = ggml.dequantize_tensor(raw, "Q3_K", block, size, (n, k), torch.bfloat16)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - base - out.numel() * out.element_size()
    check(extra <= ggml.working_bytes(), f"Q3_K {n}x{k} into bf16 on the GPU: {out.numel() * 2 / 2**30:.2f} GiB output, "
          f"{extra / 2**20:.0f} MiB of temporaries (bound {ggml.working_bytes() / 2**20:.0f} MiB)")
    rows = ggml.dequantize_blocks("Q3_K", raw[:64].reshape(-1, size)).reshape(64, k).to(torch.bfloat16)
    check(torch.equal(out[:64].view(torch.int16), rows.view(torch.int16)), "the first rows equal the whole decode of those rows (bit patterns, NaN included)")


def real_section(paths: list[Path], gpu: bool = False) -> None:
    print("4. real files" + (" (GPU decode compared with the CPU decode)" if gpu else ""))
    if not paths:
        print("     no GGUF file given or found locally; skipped")
    for path in paths:
        reader = gguf.GGUFReader(str(path), "r")
        by_type: dict[str, object] = {}
        for t in reader.tensors:
            name = t.tensor_type.name
            if name in ggml.DEQUANTIZERS and (name not in by_type or t.n_elements < by_type[name].n_elements):
                by_type[name] = t
        for name, t in sorted(by_type.items()):
            want = gguf.quants.dequantize(np.asarray(t.data), t.tensor_type)
            got = dequantize(open_gguf(path, prefixes=[t.name])[t.name], torch.float32).numpy()
            check(same(got, want), f"{path.name}: {name} tensor {t.name} {tuple(want.shape)} equals gguf-py")
            if gpu:
                on_gpu = dequantize(open_gguf(path, prefixes=[t.name], device="cuda")[t.name], torch.float32).cpu().numpy()
                close = np.allclose(on_gpu, want, rtol=1e-6, atol=0.0, equal_nan=True)
                check(close, f"{path.name}: {name} tensor decoded on the GPU equals the CPU decode (rtol 1e-6)")
        if not by_type:
            print(f"     {path.name}: no quantised tensors")


def main() -> int:
    gpu = "--gpu" in sys.argv
    args = [Path(a) for a in sys.argv[1:] if a != "--gpu"]
    if not args:
        import os

        dirs = [Path(p) for p in os.environ.get("GRAFT_MODEL_DIRS", "").split(os.pathsep) if p]
        args = sorted(f for d in dirs if d.is_dir() for f in d.rglob("*.gguf"))[:4]
    decoders_section()
    diffusers_section()
    with tempfile.TemporaryDirectory() as d:
        file_section(Path(d))
    real_section(args, gpu)
    chunk_section(gpu)
    print("FAILED" if FAILED else "all ok")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
