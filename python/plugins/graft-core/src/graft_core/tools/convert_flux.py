"""Convert a local FLUX.1 transformer into bf16 or fp8 e5m2 (or e4m3fn) safetensors in the scratch folder.

    python -m graft_core.tools.convert_flux <transformer.safetensors|.gguf> --to bf16 e5m2 [--out-dir DIR]

The source may be any loadable FLUX.1 transformer (fp8, bf16 / fp16 safetensors or GGUF; GGUF blocks are
dequantised). Tensor names stay in the reference (BFL) layout, so the result loads like any downloaded
single file. Targets: `bf16` casts every floating tensor to bf16; `e5m2` / `e4m3fn` store the 2-D
weights in that fp8 format (round to nearest, clamped to the format's finite range) and keep biases and
norm scales in bf16. Outputs are streamed tensor by tensor and written next to nothing else: the
default folder is `$GRAFT_SCRATCH_DIR/flux`, and folders inside a model root (`GRAFT_MODEL_DIRS`), the
source's folder or this repository are refused. An fp8 target is only as precise as its source: convert
from the most precise local file.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from graft.legacy import getenv

import graft_core.loading  # noqa: F401  (offline hub settings)
from graft_core.flux.transformer import PREFIXES, inspect_transformer
from graft_core.loading.gguf import dequantize
from graft_core.loading.state_dict import open_state_dict, read_header, strip_prefixes, write_safetensors

TARGETS = {"bf16": torch.bfloat16, "e5m2": torch.float8_e5m2, "e4m3fn": torch.float8_e4m3fn}


def target_dtype(target: str, shape: tuple[int, ...]) -> torch.dtype:
    """bf16 for everything, or fp8 for 2-D weights and bf16 for biases / norm scales."""
    dtype = TARGETS[target]
    return dtype if len(shape) == 2 else torch.bfloat16


def convert_tensor(tensor: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, int]:
    """`tensor` in `dtype` and the number of values clamped into the fp8 range."""
    value = dequantize(tensor, torch.float32)
    clamped = 0
    if dtype in (torch.float8_e5m2, torch.float8_e4m3fn):
        limit = torch.finfo(dtype).max
        clamped = int((value.abs() > limit).sum())
        value = value.clamp(-limit, limit)
    return value.to(dtype), clamped


def refuse_unsafe(out_dir: Path, source: Path) -> None:
    """Never write into a model root, the source's folder or this repository."""
    out = out_dir.resolve()
    roots = [Path(p).resolve() for p in getenv("GRAFT_MODEL_DIRS", "").split(os.pathsep) if p]
    roots.append(source.resolve().parent)
    repo = next((p for p in Path(__file__).resolve().parents if (p / ".git").exists()), None)
    if repo is not None:
        roots.append(repo)
    for root in roots:
        if out == root or root in out.parents:
            raise SystemExit(f"refusing to write into {out}: it is inside a model root, the source folder or the repository")


def default_out_dir() -> Path:
    scratch = getenv("GRAFT_SCRATCH_DIR")
    if not scratch:
        raise SystemExit("set GRAFT_SCRATCH_DIR or pass --out-dir")
    return Path(scratch) / "flux"


def convert(source: Path, target: str, out_dir: Path, state: dict[str, torch.Tensor]) -> Path:
    shapes = {k: tuple(v.shape) if not hasattr(v, "quant_shape") else tuple(v.quant_shape) for k, v in state.items()}
    specs = {k: (target_dtype(target, s), s) for k, s in sorted(shapes.items())}
    out = out_dir / f"{source.stem}-{target}.safetensors"
    clamped: Counter = Counter()

    def produce(name: str) -> torch.Tensor:
        value, n = convert_tensor(state[name], specs[name][0])
        clamped[name] += n
        return value

    start = time.perf_counter()
    size = write_safetensors(
        out, specs, produce, metadata={"graft.converted_from": source.name, "graft.target": target}
    )
    tensors, _ = read_header(out)
    formats = Counter(t.dtype for t in tensors.values())
    print(f"  {target}: {out.name}  {size / 2**30:.2f} GiB in {time.perf_counter() - start:.0f} s, "
          f"{len(tensors)} tensors {dict(formats)}, values clamped to the fp8 range: {sum(clamped.values())}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", type=Path)
    ap.add_argument("--to", nargs="+", choices=sorted(TARGETS), required=True)
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args(argv)
    out_dir = args.out_dir or default_out_dir()
    refuse_unsafe(out_dir, args.source)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = inspect_transformer(args.source)
    print(f"source: FLUX.1 {info.variant}, storage {info.storage}, formats {info.formats}")
    start = time.perf_counter()
    state = strip_prefixes(open_state_dict(args.source), PREFIXES)
    print(f"  read {len(state)} tensors in {time.perf_counter() - start:.0f} s")
    for target in args.to:
        out = convert(args.source, target, out_dir, state)
        check = inspect_transformer(out)
        print(f"    reads back as FLUX.1 {check.variant}, storage {check.storage}, {check.double_blocks}/{check.single_blocks} blocks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
