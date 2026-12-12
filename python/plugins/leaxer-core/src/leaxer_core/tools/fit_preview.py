"""Fit the latent -> RGB preview matrices (node-catalog.md section 4.4): least squares between model-space
latents and their VAE decodes average-pooled to latent resolution, rgb = latent @ factors + bias.

    python -m leaxer_core.tools.fit_preview --sdxl <checkpoint> --flux <transformer> --clip-l <file> \
        --t5 <fp16 file> --ae <file> --out <evidence dir> [--write]

Renders a few prompts per family through the Sampler node (in-process host, no previews), decodes them,
fits one map per arch on all but the last render and prints the residual on the fitted renders and on the
held-out one; `--write` stores `preview_matrices.json` in the plugin root, which the worker loads at init.
Writes a sheet per arch with decode and preview side by side. Run it under the GPU lock.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from leaxer_core.tools.gate_models import FluxModels, FluxPrompts, SdxlModels, free
from leaxer_core.tools.node_harness import NodeHost
from leaxer_core.tools.parity.images import grid

PLUGIN_ROOT = Path(__file__).resolve().parents[3]
PROMPTS = (
    "a red fox sitting in fresh snow at dawn, soft golden light, detailed fur, photograph",
    "a bowl of ramen on a wooden table, steam, chopsticks, food photography",
    "a sailboat on a turquoise sea under a clear blue sky, white cliffs, summer",
    "a neon-lit city street at night in the rain, reflections, purple and pink lights",
    "a green forest path with ferns and moss, sunbeams through the trees",
    "a portrait of an old man with a grey beard, dark background, studio lighting",
)


def fit(latents: list[torch.Tensor], images: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """`latents` [C, h, w] and decodes [3, 8h, 8w] in [0, 1] -> (factors [C, 3], bias [3])."""
    x = torch.cat([lat.reshape(lat.shape[0], -1).T for lat in latents]).double()
    y = torch.cat([F.avg_pool2d(img[None], 8)[0].reshape(3, -1).T for img in images]).double()
    a = torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64)], dim=1)
    sol = torch.linalg.lstsq(a, y).solution
    return sol[:-1].float(), sol[-1].float()


def preview(latent: torch.Tensor, factors: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return (latent.permute(1, 2, 0) @ factors + bias).clamp(0, 1).permute(2, 0, 1)


def rmse(latent: torch.Tensor, image: torch.Tensor, factors: torch.Tensor, bias: torch.Tensor) -> float:
    target = F.avg_pool2d(image[None], 8)[0]
    return float((preview(latent, factors, bias) - target).pow(2).mean().sqrt())


def render_all(host: NodeHost, models, conds, *, steps: int, cfg: float, sampler: str, scheduler: str) -> tuple[list, list]:
    latents, images = [], []
    for i, cond in enumerate(conds):
        run = host.run("Sampler", {"model": (models.handle, f"Model<{models.handle.arch}>"), "positive": (cond, f"Conditioning<{cond.arch}>"),
                                   "latent": (models.empty(1024, 1024), f"Latent<{models.handle.arch}>"), "seed": 1000 + i,
                                   "steps": steps, "cfg": cfg, "sampler": sampler, "scheduler": scheduler})
        lat = run.outputs["latent"].samples[0].float().cpu()
        img = models.decode(lat[None])
        latents.append(lat)
        images.append(torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1))
    return latents, images


def report(arch: str, latents, images, out: Path) -> dict:
    factors, bias = fit(latents[:-1], images[:-1])
    fitted = [rmse(lat, img, factors, bias) for lat, img in zip(latents[:-1], images[:-1])]
    held = rmse(latents[-1], images[-1], factors, bias)
    print(f"  {arch}: {factors.shape[0]} channels, fitted on {len(fitted)} renders; RMSE (0..1) fitted "
          f"{np.mean(fitted):.4f}, held out {held:.4f}; bias {[round(float(b), 4) for b in bias]}")
    rows = []
    for lat, img in zip(latents, images):
        big = F.interpolate(preview(lat, factors, bias)[None], scale_factor=8, mode="nearest")[0]
        rows.append([Image.fromarray((t.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)) for t in (img, big)])
    labels = [f"render {i + 1}" + (" (held out)" if i == len(rows) - 1 else "") for i in range(len(rows))]
    grid(rows, labels, ["VAE decode", "preview matrix"], cell=320, label_width=200).save(out / f"preview-fit-{arch}.png")
    return {"factors": [[round(float(v), 6) for v in row] for row in factors], "bias": [round(float(v), 6) for v in bias]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sdxl", type=Path, required=True)
    ap.add_argument("--flux", type=Path, required=True, help="FLUX.1 transformer (schnell renders in 4 steps)")
    ap.add_argument("--clip-l", type=Path, required=True)
    ap.add_argument("--t5", type=Path, required=True)
    ap.add_argument("--ae", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--write", action="store_true", help="write preview_matrices.json into the plugin root")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    host = NodeHost(PLUGIN_ROOT)
    matrices = {}
    print("== preview matrices: least squares, model-space latent -> decoded RGB pooled to latent size")
    sdxl = SdxlModels(host, args.sdxl, "sdxl")
    conds = [sdxl.cond(p, width=1024, height=1024) for p in PROMPTS]
    lat, img = render_all(host, sdxl, conds, steps=20, cfg=5.5, sampler="euler", scheduler="normal")
    matrices["sdxl"] = report("sdxl", lat, img, args.out)
    sdxl.close()
    text = FluxPrompts(args.clip_l, args.t5, list(PROMPTS), lengths=(256, 512))
    flux = FluxModels(host, args.flux, args.ae, "flux")
    conds = [text.cond(p, flux.variant) for p in PROMPTS]
    steps = 4 if flux.variant == "schnell" else 20
    lat, img = render_all(host, flux, conds, steps=steps, cfg=1.0, sampler="euler", scheduler="simple")
    matrices["flux1"] = report("flux1", lat, img, args.out)
    flux.close()
    free()
    if args.write:
        path = PLUGIN_ROOT / "preview_matrices.json"
        path.write_text(json.dumps(matrices, indent=1) + "\n", encoding="utf-8")
        print(f"  wrote {path.name} ({', '.join(matrices)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
