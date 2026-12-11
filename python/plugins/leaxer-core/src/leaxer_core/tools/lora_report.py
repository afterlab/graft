"""LoRA mapping report for SDXL: header-only, no weights loaded, no GPU.

    python -m leaxer_core.tools.lora_report --ckpt <sdxl-checkpoint.safetensors> <lora.safetensors>...

For each file: adapters found, matches per component (UNet / CLIP-L / CLIP-G), LoCon conv adapters,
and every unmatched, unsupported or shape-mismatched adapter by name. Exit status 1 if any file's
report is not clean (`MappingReport.ok`: an unmatched, unsupported or shape-mismatched adapter, or a
stray key), so the gate condition "0 unmatched" is explicit and agrees with the gate's own check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from leaxer_core.configs import load_config
from leaxer_core.loading.keymap import trace_ldm_unet
from leaxer_core.loading.sdxl import UNET_PREFIX, inspect_checkpoint
from leaxer_core.loading.state_dict import read_header
from leaxer_core.tools.parity.lora import build_index, map_adapters


def meta_models():
    """UNet, CLIP-L and CLIP-G built on the meta device (module names and weight shapes only)."""
    from diffusers import UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection

    from leaxer_core.loading.meta import empty_module

    return {
        "unet": empty_module(lambda: UNet2DConditionModel.from_config(load_config("sdxl", "unet"))),
        "clip_l": empty_module(lambda: CLIPTextModel(CLIPTextConfig.from_dict(load_config("clip-l")))),
        "clip_g": empty_module(lambda: CLIPTextModelWithProjection(CLIPTextConfig.from_dict(load_config("clip-g")))),
    }


def print_report(label: str, report) -> None:
    m = report.matched
    print(f"{label}")
    print(
        f"  adapters {report.adapters}  matched unet {m['unet']}  clip_l {m['clip_l']}  clip_g {m['clip_g']}"
        f"  (conv kxk adapters {report.conv_adapters})"
    )
    print(
        f"  unmatched {len(report.unmatched)}  unsupported {len(report.unsupported)}  "
        f"shape errors {len(report.shape_errors)}  stray keys {len(report.stray_keys)}"
    )
    for name in report.unmatched:
        print(f"    unmatched   {name}")
    for name, kind in report.unsupported:
        print(f"    unsupported {name} ({kind})")
    for line in report.shape_errors:
        print(f"    shape       {line}")
    for key in report.stray_keys:
        print(f"    stray       {key}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True, help="SDXL checkpoint whose UNet key list is traced")
    ap.add_argument("loras", nargs="+")
    args = ap.parse_args(argv)

    shapes, _ = inspect_checkpoint(args.ckpt)
    unet_shapes = {k[len(UNET_PREFIX) :]: s for k, s in shapes.items() if k.startswith(UNET_PREFIX)}
    models = meta_models()
    traced = trace_ldm_unet(unet_shapes, load_config("sdxl", "unet"))
    untraced = sorted(set(unet_shapes) - set(traced))
    print(f"traced LDM -> diffusers map: {len(traced)} of {len(unet_shapes)} UNet parameters ({len(untraced)} untraced)")
    for key in untraced:
        print(f"    untraced    {key}")
    index = build_index(traced, models)
    print(f"target index: {len(index)} flattened module names (traced LDM map + diffusers/HF module names)")
    failed = 0
    for i, path in enumerate(args.loras):
        tensors, meta = read_header(path)
        _, report = map_adapters({k: v.shape for k, v in tensors.items()}, index, models)
        module = meta.get("ss_network_module", "?")
        print_report(f"[{i}] {Path(path).suffix} file, network module {module}", report)
        failed += not report.ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
