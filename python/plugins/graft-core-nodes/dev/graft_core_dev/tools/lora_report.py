"""LoRA mapping report: header-only (no weights loaded, no GPU), through the same engine LoadLoRA uses.

    python -m graft_core_dev.tools.lora_report --base <SDXL checkpoint | FLUX transformer> <lora.safetensors>...

The base file decides the family (a FLUX.1 transformer, else an SDXL checkpoint) and drives the key-map trace.
For each LoRA: its layout, adapter kinds, matches per component (UNet or transformer, CLIP-L, CLIP-G or T5) and
every unmatched, unsupported, shape-mismatched or stray key by name. Exit status 1 if any report is not clean
(`MappingReport.ok`), so the gate condition "0 unmatched" is explicit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from graft_core.flux.transformer import UnsupportedTransformer, inspect_transformer
from graft_core_dev.tools.helpers import header_tensors
from graft_core.loras.mapping import MappingReport, plan_file
from graft_core.loras.targets import TargetIndex, clip_indexes, model_index


def base_arch(path: str) -> str:
    try:
        return inspect_transformer(path).arch
    except UnsupportedTransformer:
        return "sdxl"


def print_report(label: str, report: MappingReport) -> None:
    print(label)
    print(f"  {report.summary()}")
    print(f"  conv kxk adapters {report.conv_adapters}")
    for line in report.problems(limit=10_000):
        print(f"    {line}")


def describe_index(index: TargetIndex) -> str:
    model = index.namespaces["model"]
    sources = {id(s): s for s in model.sources.values()}.values()
    fused = sum(1 for s in sources if len(s.targets) > 1 or s.targets[0].runs is not None)
    return f"{len(sources)} weight modules, {fused} of them fused or row-mapped (one file module feeding several live modules)"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="the base model file whose key list the maps are traced from")
    ap.add_argument("loras", nargs="+")
    args = ap.parse_args(argv)

    arch = base_arch(args.base)
    index = TargetIndex(arch.split(".")[0], {"model": model_index(arch, args.base), **clip_indexes(arch)})
    print(f"base: {arch}; model index: {describe_index(index)}")
    failed = 0
    for i, path in enumerate(args.loras):
        tensors, meta = header_tensors(path)
        _, report = plan_file(tensors, meta, index, ("model", "te1", "te2"))
        print_report(f"[{i}] {Path(path).suffix} file, {len(tensors)} tensors", report)
        failed += not report.ok
    print(f"exit {1 if failed else 0}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
