"""Fit the latent -> RGB preview matrices (node-catalog.md section 4.4): least squares between model-space
latents and their VAE decodes average-pooled to latent resolution, rgb = latent @ factors + bias.

    python -m graft_core.tools.fit_preview --sdxl <checkpoint> [--flux <transformer> --clip-l <file> --t5 <fp16 file> --ae <file>] \
        --out <evidence dir> [--only sdxl|flux1] [--write]

Renders the prompts per family through the Sampler node (in-process host, no previews; SDXL alternates euler / normal and
dpmpp_2m / karras), decodes them, fits one map per arch on all but the last `HELD_OUT` renders and prints, for the matrix in
`preview_matrices.json` now and for the new fit, the RMSE and the mean absolute error in 0..255 on the fitted and on the held-out
renders; `--write` stores the new matrices (an arch that was not rendered keeps its entry), which the worker loads at init.
Writes a sheet per arch with decode, the current preview and the refitted one side by side. Run it under the GPU lock.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from graft_core.tools.gate_models import FluxModels, FluxPrompts, SdxlModels, free
from graft_core.tools.node_harness import NodeHost
from graft_core.tools.parity.images import grid

PLUGIN_ROOT = Path(__file__).resolve().parents[3]
PROMPTS = (
    "a red fox sitting in fresh snow at dawn, soft golden light, detailed fur, photograph",
    "a bowl of ramen on a wooden table, steam, chopsticks, food photography",
    "a sailboat on a turquoise sea under a clear blue sky, white cliffs, summer",
    "a neon-lit city street at night in the rain, reflections, purple and pink lights",
    "a green forest path with ferns and moss, sunbeams through the trees",
    "a portrait of an old man with a grey beard, dark background, studio lighting",
)
SDXL_PROMPTS = PROMPTS + (
    "anime illustration, a girl in a red kimono under cherry blossoms, red shrine gate, pink petals",
    "a yellow taxi on a busy street in new york, daylight, people crossing, photograph",
    "a field of purple lavender at sunset, orange sky, a lone tree on the horizon",
    "a white cat on a blue velvet sofa, soft window light, cozy room",
    "a medieval knight in silver armour in a dark castle hall, torches, dramatic light",
    "anime illustration, a boy with green hair in a school uniform on a rooftop, blue sky, white clouds",
    "a tropical beach with palm trees, turquoise water and white sand, bright midday sun",
    "an astronaut floating in space above a blue planet, stars, cinematic",
    "a bowl of fresh fruit, oranges, red apples, green grapes and bananas, still life painting",
    "anime illustration, a woman in a red kimono walking in a snowy village at night, warm lanterns",
)
HELD_OUT = 2


def fit(latents: list[torch.Tensor], images: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """`latents` [C, h, w] and decodes [3, 8h, 8w] in [0, 1] -> (factors [C, 3], bias [3])."""
    x = torch.cat([lat.reshape(lat.shape[0], -1).T for lat in latents]).double()
    y = torch.cat([F.avg_pool2d(img[None], 8)[0].reshape(3, -1).T for img in images]).double()
    a = torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64)], dim=1)
    sol = torch.linalg.lstsq(a, y).solution
    return sol[:-1].float(), sol[-1].float()


def _sqrtm(m: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    w, v = torch.linalg.eigh(m)
    w = w.clamp_min(1e-12)
    return v @ torch.diag(w.rsqrt() if inverse else w.sqrt()) @ v.T


def match_colour(latents: list[torch.Tensor], images: list[torch.Tensor], factors: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Least squares shrinks what the four channels cannot fully explain, so its previews come out greyer than the decodes.
    This keeps the fitted colour directions and maps the previews' RGB covariance onto the decodes' (the linear map between
    the two Gaussians closest to the identity), with the means matched."""
    x = torch.cat([lat.reshape(lat.shape[0], -1).T for lat in latents]).double()
    y = torch.cat([F.avg_pool2d(img[None], 8)[0].reshape(3, -1).T for img in images]).double()
    p = x @ factors.double() + bias.double()
    sp, sy = torch.cov(p.T), torch.cov(y.T)
    root = _sqrtm(sp)
    c = _sqrtm(sp, inverse=True) @ _sqrtm(root @ sy @ root) @ _sqrtm(sp, inverse=True)
    f = factors.double() @ c
    return f.float(), (y.mean(0) - x.mean(0) @ f).float()


def chroma255(latent: torch.Tensor, image: torch.Tensor, factors: torch.Tensor, bias: torch.Tensor) -> tuple[float, float]:
    """Mean colourfulness (max - min channel) of the preview and of the pooled decode, 0..255."""
    p, t = preview(latent, factors, bias), F.avg_pool2d(image[None], 8)[0]
    spread = lambda v: float((v.max(0).values - v.min(0).values).mean() * 255)  # noqa: E731
    return spread(p), spread(t)


def preview(latent: torch.Tensor, factors: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return (latent.permute(1, 2, 0) @ factors + bias).clamp(0, 1).permute(2, 0, 1)


def rmse(latent: torch.Tensor, image: torch.Tensor, factors: torch.Tensor, bias: torch.Tensor) -> float:
    target = F.avg_pool2d(image[None], 8)[0]
    return float((preview(latent, factors, bias) - target).pow(2).mean().sqrt())


def mae255(latent: torch.Tensor, image: torch.Tensor, factors: torch.Tensor, bias: torch.Tensor) -> float:
    target = F.avg_pool2d(image[None], 8)[0]
    return float((preview(latent, factors, bias) - target).abs().mean() * 255)


def render_all(host: NodeHost, models, conds, *, steps: int, cfg: float, schedules: list[tuple[str, str]]) -> tuple[list, list]:
    latents, images = [], []
    for i, cond in enumerate(conds):
        sampler, scheduler = schedules[i % len(schedules)]
        run = host.run("Sampler", {"model": (models.handle, f"Model<{models.handle.arch}>"), "positive": (cond, f"Conditioning<{cond.arch}>"),
                                   "latent": (models.empty(1024, 1024), f"Latent<{models.handle.arch}>"), "seed": 1000 + i,
                                   "steps": steps, "cfg": cfg, "sampler": sampler, "scheduler": scheduler})
        lat = run.outputs["latent"].samples[0].float().cpu()
        img = models.decode(lat[None])
        latents.append(lat)
        images.append(torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1))
    return latents, images


def report(arch: str, latents, images, out: Path, current: dict | None) -> dict:
    n = len(latents) - HELD_OUT
    ls = fit(latents[:n], images[:n])
    factors, bias = match_colour(latents[:n], images[:n], *ls)
    old = None if current is None else (torch.tensor(current["factors"]), torch.tensor(current["bias"]))
    for name, fb in [("current", old), ("least squares", ls), ("refit (colour-matched)", (factors, bias))]:
        if fb is None:
            continue
        fitted = [mae255(lat, img, *fb) for lat, img in zip(latents[:n], images[:n])]
        held = [mae255(lat, img, *fb) for lat, img in zip(latents[n:], images[n:])]
        rm = [rmse(lat, img, *fb) for lat, img in zip(latents, images)]
        chroma = np.array([chroma255(lat, img, *fb) for lat, img in zip(latents[n:], images[n:])]).mean(0)
        print(f"  {arch} {name}: mean abs error (0..255) fitted {np.mean(fitted):.2f}, held out {np.mean(held):.2f} "
              f"(per held-out render {', '.join(f'{v:.2f}' for v in held)}); RMSE (0..1) all {np.mean(rm):.4f}; "
              f"held-out colourfulness {chroma[0]:.1f} (decode {chroma[1]:.1f})")
    print(f"  {arch}: {factors.shape[0]} channels, fitted on {n} renders, {HELD_OUT} held out; bias {[round(float(v), 4) for v in bias]}")
    rows = []
    for lat, img in zip(latents, images):
        cells = [img]
        if old is not None:
            cells.append(F.interpolate(preview(lat, *old)[None], scale_factor=8, mode="nearest")[0])
        cells.append(F.interpolate(preview(lat, factors, bias)[None], scale_factor=8, mode="nearest")[0])
        rows.append([Image.fromarray((t.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)) for t in cells])
    labels = [f"render {i + 1}" + (" (held out)" if i >= n else "") for i in range(len(rows))]
    columns = ["VAE decode", *(["current matrix"] if old is not None else []), "refitted matrix"]
    grid(rows, labels, columns, cell=320, label_width=200).save(out / f"preview-fit-{arch}.png")
    return {"factors": [[round(float(v), 6) for v in row] for row in factors], "bias": [round(float(v), 6) for v in bias]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sdxl", type=Path)
    ap.add_argument("--flux", type=Path, help="FLUX.1 transformer (schnell renders in 4 steps)")
    ap.add_argument("--clip-l", type=Path)
    ap.add_argument("--t5", type=Path)
    ap.add_argument("--ae", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", choices=["sdxl", "flux1"], default=None, help="fit one family; the other keeps its entry")
    ap.add_argument("--write", action="store_true", help="write preview_matrices.json into the plugin root")
    ap.add_argument("--renders", type=Path, help="keep the renders here (torch file) and reuse them on the next run")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    path = PLUGIN_ROOT / "preview_matrices.json"
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    matrices = dict(current)
    host = NodeHost(PLUGIN_ROOT)
    print("== preview matrices: least squares, model-space latent -> decoded RGB pooled to latent size")
    if args.only in (None, "sdxl"):
        if args.sdxl is None:
            ap.error("--sdxl is required unless --only flux1")
        if args.renders is not None and args.renders.exists():
            lat, img = torch.load(args.renders)
        else:
            sdxl = SdxlModels(host, args.sdxl, "sdxl")
            conds = [sdxl.cond(p, width=1024, height=1024) for p in SDXL_PROMPTS]
            lat, img = render_all(host, sdxl, conds, steps=20, cfg=5.5, schedules=[("euler", "normal"), ("dpmpp_2m", "karras")])
            sdxl.close()
            if args.renders is not None:
                torch.save((lat, img), args.renders)
        matrices["sdxl"] = report("sdxl", lat, img, args.out, current.get("sdxl"))
    if args.only in (None, "flux1"):
        if None in (args.flux, args.clip_l, args.t5, args.ae):
            ap.error("--flux, --clip-l, --t5 and --ae are required unless --only sdxl")
        text = FluxPrompts(args.clip_l, args.t5, list(PROMPTS), lengths=(256, 512))
        flux = FluxModels(host, args.flux, args.ae, "flux")
        conds = [text.cond(p, flux.variant) for p in PROMPTS]
        steps = 4 if flux.variant == "schnell" else 20
        lat, img = render_all(host, flux, conds, steps=steps, cfg=1.0, schedules=[("euler", "simple")])
        matrices["flux1"] = report("flux1", lat, img, args.out, current.get("flux1"))
        flux.close()
    free()
    if args.write:
        path.write_text(json.dumps(matrices, indent=1) + "\n", encoding="utf-8")
        print(f"  wrote {path.name} ({', '.join(matrices)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
