"""Fit the latent -> RGB preview maps (node-catalog.md section 4.4) from model-space latents and their VAE decodes
average-pooled to latent resolution: a per-pixel least-squares map (`factors` + `bias`) for every arch and, for SDXL,
a small convolution map (`layers`, see `preview_maps`) that the worker uses in its place.

    python -m graft_core_dev.tools.fit_preview --sdxl <checkpoint> [--sdxl-check <second SDXL checkpoint>] \
        [--flux <transformer> --clip-l <file> --t5 <fp16 file> --ae <file>] --out <evidence dir> [--only sdxl|flux1] \
        [--renders <dir>] [--write]

Renders the prompts per family through the Sampler node (in-process host, no previews; SDXL alternates euler / normal and
dpmpp_2m / karras), decodes them, fits on all but the last `HELD_OUT` renders and scores the map in `preview_matrices.json`
now, least squares and the new map on the held-out renders (the last ones, and every render of `--sdxl-check`, a second
checkpoint the fit never sees): mean absolute error in 0..255 and the hue, saturation and error of the decodes' saturated
reds, all through the worker's preview code. `--write` stores the new maps (an arch that was not rendered keeps its entry),
which the worker loads at init. Writes a sheet per arch with decode, the current preview and the new one for the held-out
renders. Run it under the GPU lock.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from graft_core_dev.tools.gate_models import FluxModels, FluxPrompts, SdxlModels, free
from graft_core_dev.tools.node_harness import NodeHost
from graft_core_dev.tools.parity.images import grid
from graft_core_dev.tools.preview_maps import fit_conv, fit_linear, line, render_map, score

PLUGIN_ROOT = Path(__file__).resolve().parents[3]
PROMPTS = (
    "a red fox sitting in fresh snow at dawn, soft golden light, detailed fur, photograph",
    "a bowl of ramen on a wooden table, steam, chopsticks, food photography",
    "a sailboat on a turquoise sea under a clear blue sky, white cliffs, summer",
    "a neon-lit city street at night in the rain, reflections, purple and pink lights",
    "a green forest path with ferns and moss, sunbeams through the trees",
    "a portrait of an old man with a grey beard, dark background, studio lighting",
)
COLOUR_PROMPTS = (
    "a woman in a bright red dress walking on a white beach, blue sea, photograph",
    "a red sports car parked in front of a white wall, sunny day, photograph",
    "a basket of strawberries and red cherries on a green tablecloth, food photography",
    "a bouquet of red roses on a black background, studio photograph",
    "anime illustration, a girl with long red hair in a red hoodie, city street, autumn leaves",
    "a red double-decker bus on a london street, grey sky, photograph",
    "anime illustration, a shrine maiden in red and white clothes, torii gates, green hills",
    "a bowl of tomato soup with basil, overhead shot, rustic table",
    "a parrot with red, blue and yellow feathers on a branch, jungle, photograph",
    "a hot air balloon, red and orange stripes, over green fields at sunrise",
    "a portrait of a young woman with freckles and red lipstick, soft light",
    "a fire truck with flashing lights on a city street at dusk, photograph",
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
) + COLOUR_PROMPTS + (
    "a bowl of fresh fruit, oranges, red apples, green grapes and bananas, still life painting",
    "anime illustration, a woman in a red kimono walking in a snowy village at night, warm lanterns",
)
HELD_OUT = 2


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


def report(arch: str, latents, images, out: Path, current: dict | None, held: list[tuple[str, list, list]], conv: bool) -> dict:
    """Fit on all but the last `HELD_OUT` renders; score on those and on every extra held-out set."""
    n = len(latents) - HELD_OUT
    held = [("held out", latents[n:], images[n:]), *held]
    new = fit_linear(latents[:n], images[:n])
    maps = [("current", current), ("least squares", dict(new))]
    if conv:
        new["layers"] = fit_conv(latents[:n], images[:n])
        maps.append(("conv map", new))
    for name, entry in maps:
        if entry is None:
            continue
        print(f"  {arch} {name}: fitted {score(latents[:n], images[:n], entry)['mae']:.2f}/255")
        for label, lat, img in held:
            print(f"    {label} ({len(lat)}): {line(name, score(lat, img, entry))}")
    print(f"  {arch}: {len(latents[0])} channels, fitted on {n} renders; written: least squares"
          + (f" + conv map ({sum(np.asarray(layer['kernel']).size + len(layer['bias']) for layer in new['layers'])} numbers)" if conv else ""))
    rows, labels = [], []
    for label, lat, img in held:
        for i, (lt, im) in enumerate(zip(lat, img)):
            cells = [im.permute(1, 2, 0).numpy()] + [np.kron(render_map(lt, e), np.ones((8, 8, 1))) for _, e in (maps[0], maps[-1]) if e is not None]
            rows.append([Image.fromarray((c * 255).round().astype(np.uint8)) for c in cells])
            labels.append(f"{label} {i + 1}")
    columns = ["VAE decode", *(["current map"] if current is not None else []), "new map"]
    grid(rows, labels, columns, cell=320, label_width=200).save(out / f"preview-fit-{arch}.png")
    return new


def dump(matrices: dict) -> str:
    """Indented JSON with every innermost list of numbers on one line."""
    text = json.dumps(matrices, indent=1)
    return re.sub(r"\[[^\[\]{}]*\]", lambda m: "[" + ", ".join(v.strip() for v in m.group(0)[1:-1].split(",") if v.strip()) + "]", text) + "\n"


def renders(cache: Path | None, make) -> tuple[list, list]:
    if cache is not None and cache.exists():
        return torch.load(cache)
    lat, img = make()
    if cache is not None:
        torch.save((lat, img), cache)
    return lat, img


def sdxl_renders(host: NodeHost, path: Path, label: str, prompts) -> tuple[list, list]:
    sdxl = SdxlModels(host, path, label)
    conds = [sdxl.cond(p, width=1024, height=1024) for p in prompts]
    out = render_all(host, sdxl, conds, steps=20, cfg=5.5, schedules=[("euler", "normal"), ("dpmpp_2m", "karras")])
    sdxl.close()
    free()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sdxl", type=Path)
    ap.add_argument("--sdxl-check", type=Path, help="a second SDXL checkpoint: its renders of the colour prompts are held out")
    ap.add_argument("--flux", type=Path, help="FLUX.1 transformer (schnell renders in 4 steps)")
    ap.add_argument("--clip-l", type=Path)
    ap.add_argument("--t5", type=Path)
    ap.add_argument("--ae", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", choices=["sdxl", "flux1"], default=None, help="fit one family; the other keeps its entry")
    ap.add_argument("--write", action="store_true", help="write preview_matrices.json into the plugin root")
    ap.add_argument("--renders", type=Path, help="keep the renders in this folder (torch files) and reuse them on the next run")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    path = PLUGIN_ROOT / "preview_matrices.json"
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    matrices = dict(current)
    host = NodeHost(PLUGIN_ROOT)
    cache = (lambda name: args.renders / f"renders-{name}.pt") if args.renders is not None else (lambda name: None)
    if args.renders is not None:
        args.renders.mkdir(parents=True, exist_ok=True)
    print("== preview maps: model-space latent -> decoded RGB pooled to latent size")
    if args.only in (None, "sdxl"):
        if args.sdxl is None:
            ap.error("--sdxl is required unless --only flux1")
        lat, img = renders(cache("sdxl"), lambda: sdxl_renders(host, args.sdxl, "sdxl", SDXL_PROMPTS))
        held = []
        if args.sdxl_check is not None:
            held.append(("second checkpoint", *renders(cache("sdxl-check"), lambda: sdxl_renders(host, args.sdxl_check, "check", COLOUR_PROMPTS))))
        matrices["sdxl"] = report("sdxl", lat, img, args.out, current.get("sdxl"), held, conv=True)
    if args.only in (None, "flux1"):
        if None in (args.flux, args.clip_l, args.t5, args.ae):
            ap.error("--flux, --clip-l, --t5 and --ae are required unless --only sdxl")
        text = FluxPrompts(args.clip_l, args.t5, list(PROMPTS), lengths=(256, 512))
        flux = FluxModels(host, args.flux, args.ae, "flux")
        conds = [text.cond(p, flux.variant) for p in PROMPTS]
        steps = 4 if flux.variant == "schnell" else 20
        lat, img = render_all(host, flux, conds, steps=steps, cfg=1.0, schedules=[("euler", "simple")])
        matrices["flux1"] = report("flux1", lat, img, args.out, current.get("flux1"), [], conv=False)
        flux.close()
    free()
    if args.write:
        path.write_text(dump(matrices), encoding="utf-8")
        print(f"  wrote {path.name} ({', '.join(matrices)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
