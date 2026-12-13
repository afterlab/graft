"""Tiled-upscale gate: TiledUpscale on a real SDXL checkpoint through the worker's executor.

    python -m graft_core_dev.tiled_gate --checkpoint <sdxl eps checkpoint> --source <1024x1024 image> \
        --upscale-model <file> --out <evidence dir>

Renders the same 2x upscale with every seam-fix mode (default feather, and a hard setting with no feather and no
context where the seams show), measures the jump across the tile seams, saves seam crops side by side, runs the
upscale-model variant, and checks that progress counts tiles x steps. Run under the GPU lock.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import graft as g
import torch
from PIL import Image

from graft_core_dev.image_gate_host import PLUGIN_ROOT, SinkHost, sheet
from graft_core.image.tensors import to_pil
from graft_core.tiled.grid import SEAM_MODES, build_passes

SEED, STEPS = 20261212, 20


def seam_jump(image: torch.Tensor, seams_x: list[int], seams_y: list[int]) -> float:
    """Mean absolute step across the seam columns / rows relative to the same step one tile-quarter away; about 1
    for an invisible seam, above 1 where a seam stands out. `image` is `[H, W, 3]`."""
    def step(a: torch.Tensor, at: int, axis: int) -> float:
        d = (a.narrow(axis, at, 1) - a.narrow(axis, at - 1, 1)).abs().mean()
        return float(d)

    ratios = []
    for x in seams_x:
        ref = sum(step(image, x + o, 1) for o in (-24, -16, -8, 8, 16, 24)) / 6
        ratios.append(step(image, x, 1) / max(ref, 1e-6))
    for y in seams_y:
        ref = sum(step(image, y + o, 0) for o in (-24, -16, -8, 8, 16, 24)) / 6
        ratios.append(step(image, y, 0) / max(ref, 1e-6))
    return sum(ratios) / len(ratios)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--upscale-model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tile", type=int, default=1024)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.init()
    host = SinkHost(PLUGIN_ROOT)
    from graft_core.image.load import load_frames
    from graft_core_dev.tools.gate_models import SdxlModels
    from graft_core_dev.tools.sdxl_gate import NEGATIVE, PROMPT

    image, _ = load_frames(args.source)
    models = SdxlModels(host, args.checkpoint, "tiled-gate")
    pos = models.cond(PROMPT, width=args.tile, height=args.tile)
    neg = models.cond(NEGATIVE, width=args.tile, height=args.tile)
    vae = models.vae.to("cpu")
    handle = host.model({"loader": "graft_core.gate.vae", "key": "gate:vae", "arch": "sdxl", "name": "gate vae", "can_encode": True},
                        load=lambda: vae, label="gate VAE")
    upscale = host.run("LoadUpscaleModel", {"file": host.model_file(args.upscale_model, "upscale")}).outputs["upscale_model"]

    base = {"image": (g.ImageValue(image), "Image"), "model": (models.handle, "Model<sdxl>"), "positive": (pos, "Conditioning<sdxl>"),
            "negative": (neg, "Conditioning<sdxl>"), "vae": (handle, "Vae<sdxl>"), "upscale_by": 2.0, "tile_width": args.tile, "tile_height": args.tile,
            "seed": SEED, "steps": STEPS, "cfg": 5.5, "sampler": "dpmpp_2m", "scheduler": "karras", "tiled_decode": False,
            "seam_fix_denoise": 0.4, "seam_fix_width": 128, "seam_fix_padding": 64}
    width = height = int(image.shape[1] * 2)
    passes = build_passes(width, height, args.tile, args.tile, "half_tile_intersections", 128)
    print(f"geometry {width}x{height}, tile {args.tile}: " + ", ".join(f"{p.name} {len(p.rects)}" for p in passes))
    seams = [r.x for r in passes[0].rects if r.x > 0][:1], [r.y for r in passes[0].rects if r.y > 0][:1]
    print(f"seams at x={seams[0]}, y={seams[1]}")

    def render(label: str, **kw):
        t = time.time()
        r = host.run("TiledUpscale", {**base, **kw})
        result = r.outputs["image"].tensor
        done = r.progress[-1] if r.progress else None
        print(f"  {label}: {tuple(result.shape)} in {time.time() - t:.1f} s, {len(r.progress)} progress reports, last {done}, "
              f"seam jump {seam_jump(result[0], *seams):.3f}, peak VRAM {(r.peak_vram_bytes or 0) / 2**30:.1f} GiB")
        to_pil(result[0]).save(out / f"tiled-{label}.png")
        return result[0]

    results: dict[str, torch.Tensor] = {}
    print("== default feather (padding 64, blur 16, denoise 0.4)")
    for mode in SEAM_MODES:
        results[f"default-{mode}"] = render(f"default-{mode}", tile_padding=64, mask_blur=16, denoise=0.4, seam_fix=mode)
    print("== hard setting (no padding, no feather): the seams the fix modes exist for")
    for mode in SEAM_MODES:
        results[f"hard-{mode}"] = render(f"hard-{mode}", tile_padding=0, mask_blur=0, denoise=0.55, seam_fix_denoise=0.45, seam_fix=mode)
    print("== through the upscale model first")
    results["model-half_tile"] = render("model-half_tile", upscale_model=(upscale, "Opaque<graft.core.upscale_model>"), tile_padding=64, mask_blur=16,
                                        denoise=0.3, seam_fix="half_tile")
    print("== same settings twice")
    again = render("repeat", tile_padding=64, mask_blur=16, denoise=0.4, seam_fix="none")
    print(f"  repeat equals the first default-none render: {bool(torch.equal(again, results['default-none']))}")

    sx, sy = seams[0][0], seams[1][0]
    box = (sx - 256, sy - 256, sx + 256, sy + 256)
    for family, title in (("default", "default feather"), ("hard", "hard setting")):
        cells = [to_pil(results[f"{family}-{m}"]).crop(box) for m in SEAM_MODES]
        sheet(cells, [f"{title}: seam_fix {m}" for m in SEAM_MODES], columns=4, cell=512).save(out / f"seam-crops-{family}.png")
    diff = (results["hard-none"] - results["hard-half_tile"]).abs().mul(6).clamp(0, 1)
    sheet([to_pil(results["hard-none"]).crop(box), to_pil(results["hard-half_tile_intersections"]).crop(box), to_pil(diff).crop(box)],
          ["hard, none", "hard, half_tile_intersections", "difference x6 (none vs half_tile)"], columns=3, cell=512).save(out / "seam-crops-hard-diff.png")
    pre = Image.open(args.source).resize((width, height), Image.Resampling.LANCZOS)
    sheet([pre.crop(box), to_pil(results["default-none"]).crop(box), to_pil(results["model-half_tile"]).crop(box)],
          ["Lanczos 2x only", "tiled upscale, seam_fix none", "upscale model + tiled, half_tile"], columns=3, cell=512).save(out / "tiled-detail.png")
    models.close()


if __name__ == "__main__":
    main()
