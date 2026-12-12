"""CT1 gate: SDXL ControlNet end to end on a real checkpoint and a real photo (run under the GPU lock).

    python -m leaxer_control.tools.gate_sdxl --ckpt <sdxl.safetensors> --canny-cn <controlnet-sdxl-canny.safetensors> \
        --union-cn <controlnet-sdxl-union.safetensors> --tile-cn <controlnet-sdxl-tile.safetensors> \
        --photo <photo.jpg> --depth <depth-map.png> --out <dir>

LoadCheckpoint, TextEncodeSDXL, LoadImage and VAEDecode run as core nodes on the in-process host, Canny as
this plugin's node; sampling drives the core pieces with the controlled UNet (`gate_support`). Renders at
1024 px with one seed: no control (also through the core Sampler node: same latent), single-type canny at
strength 0 / 0.5 / 1, windows 0-0.5 and 0.5-1, control on the positive only, the union model typed canny
and depth on their maps, tile alone and canny + tile stacked. Two calls (canny and union canny) are saved
with their inputs and residuals for the differential against the reference implementation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import leaxer as lx
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

from leaxer_control import hint as hints
from leaxer_control.controls import UNION_TYPES, Control, controls_of, with_control_all
from leaxer_control.loaders.controlnet import controlnet_descriptor
from leaxer_control.tools.gate_support import PLUGIN_ROOT, Rendered, render, task_context
from leaxer_core.image.gate_host import SinkHost, sheet
from leaxer_core.sampling.run import Request
from leaxer_core.tools.gate_runner import PLUGIN_ROOT as CORE_ROOT
from leaxer_core.tools.node_harness import NodeHost
from leaxer_core.tools.nodes_gate import model_file, pil
from leaxer_core.tools.parity.images import tensor_hash

SEED = 20261212
SIZE = 1024
PROMPT = "scenery, no humans, mountain, cliff, lake, cloudy sky, grass, valley, landscape, masterpiece, best quality"
NEGATIVE = "lowres, worst quality, low quality, blurry, text, watermark, signature"
CAPTURE_CALL = 10  # the 11th UNet call (step 11 of 24 with cfg): mid-schedule inputs for the differential


class Gate:
    def __init__(self, args: argparse.Namespace):
        self.args, self.out = args, Path(args.out)
        (self.out / "differential").mkdir(parents=True, exist_ok=True)
        self.core = NodeHost(CORE_ROOT)
        self.plugin = NodeHost(PLUGIN_ROOT)
        self.ctx = task_context(self.core, torch.device("cuda"))
        self.req = Request(seed=SEED, steps=args.steps, cfg=args.cfg, sampler=args.sampler, scheduler=args.scheduler)
        self.cells: list[tuple[Image.Image, str]] = []
        self.timing: list[tuple[str, Rendered]] = []

    # -- inputs --

    def load(self) -> None:
        r = self.core.run("LoadCheckpoint", {"ckpt": model_file(self.args.ckpt, "checkpoint")})
        print(f"LoadCheckpoint: {' | '.join(r.logs)}")
        self.ck = r.outputs
        enc = lambda text: self.core.run("TextEncodeSDXL", {"clip": (self.ck["clip"], "Clip<sdxl>"), "text": text}).outputs["conditioning"]  # noqa: E731
        self.positive, self.negative = enc(PROMPT), enc(NEGATIVE)
        photo = self.core.run("LoadImage", {"file": SinkHost.file(Path(self.args.photo), "image/jpeg")}).outputs["image"]
        self.photo = photo.tensor
        run = self.plugin.run("Canny", {"image": (photo, "Image"), "low": 100, "high": 200, "resolution": 1024})
        self.canny = run.outputs["map"].tensor
        print(f"photo {tuple(self.photo.shape)}; Canny node {run.ms} ms -> map {tuple(self.canny.shape)}, "
              f"edge pixels {(self.canny[..., 0] > 0.5).float().mean().item():.3%}")
        pil(lx.ImageValue(self.canny)).save(self.out / "canny-map.png")
        depth = Image.open(self.args.depth).convert("RGB")
        self.depth = torch.from_numpy(np.asarray(depth, dtype=np.float32) / 255.0).unsqueeze(0)
        self.cells += [(pil(lx.ImageValue(self.photo)), "source photo"), (pil(lx.ImageValue(self.canny)), "Canny 100/200 @1024"),
                       (depth, "depth map (union input)")]
        self.hint_modes()
        self.cn = {name: controlnet_descriptor(getattr(self.args, f"{name}_cn"), name=f"{name} ControlNet")
                   for name in ("canny", "union", "tile")}
        for name, d in self.cn.items():
            print(f"descriptor {name}: family {d['family']}, layout {d['layout']}, config {d['config_source']}, dtype {d['dtype']}, "
                  f"{d['bytes'] / 2**30:.2f} GiB, key {d['key'][:16]}")

    def hint_modes(self) -> None:
        """The canny map prepared for a square latent by each resize mode, and cut to a region (right half)."""
        region = SimpleNamespace(x=750, y=0, width=750, height=1000, frame_width=1500, frame_height=1000)
        cases = [("crop", None, 1024, 1024), ("fit", None, 1024, 1024), ("stretch", None, 1024, 1024), ("crop", region, 768, 1024)]
        cells, labels = [], []
        for mode, reg, w, h in cases:
            x = hints.prepare(self.canny, w, h, mode, reg)
            cells.append(pil(lx.ImageValue(x.permute(0, 2, 3, 1))))
            labels.append(f"{mode} -> {w}x{h}, {hints.describe(reg)}")
            print(f"  hint {labels[-1]}: {tuple(x.shape)}")
        sheet(cells, labels, columns=4, cell=384).save(self.out / "hint-modes.png")

    def control(self, name: str, image: torch.Tensor, strength: float = 1.0, window: tuple[float, float] = (0.0, 1.0),
                control_type: str | None = None, mask: torch.Tensor | None = None) -> Control:
        d = self.cn[name]
        return Control(model=d, family=d["family"], hint=image, strength=strength, start_percent=window[0], end_percent=window[1],
                       control_type=UNION_TYPES[control_type] if control_type else None, resize="crop", mask=mask)

    # -- renders --

    def render(self, label: str, controls: list[Control], *, negative_too: bool = True, capture: str | None = None) -> Rendered:
        pos, neg = self.positive, self.negative
        for c in controls:
            pos = with_control_all(pos, c)
            if negative_too:
                neg = with_control_all(neg, c)
        r = render(self.ctx, self.ck["model"], pos, neg, SIZE, SIZE, self.req, capture=CAPTURE_CALL if capture else None)
        image = pil(self.core.run("VAEDecode", {"vae": (self.ck["vae"], "Vae<sdxl>"),
                                                "latent": (lx.LatentValue(samples=r.latent, arch="sdxl"), "Latent<sdxl>")}).outputs["image"])
        slug = label.replace(" ", "-").replace("/", "-").replace("+", "plus").replace(".", "")
        image.save(self.out / f"render-{slug}.png")
        print(f"  {label}: latent {r.hash}; {r.step_ms:.0f} ms/step, peak VRAM {r.peak_vram / 2**30:.2f} GiB, "
              f"{r.calls} UNet calls ({r.with_residuals} with residuals), {r.forwards} ControlNet forwards -> render-{slug}.png")
        self.cells.append((image, label))
        self.timing.append((label, r))
        if capture:
            self.save_capture(capture, r, pos, neg)
        return r

    def save_capture(self, name: str, r: Rendered, pos: lx.ConditioningValue, neg: lx.ConditioningValue) -> None:
        """Inputs and residuals of one call (both rows: positive and negative) for the reference comparison."""
        cap = r.captured
        rows = cap["entries"]
        b = cap["x_in"].shape[0] // len(rows)
        c = controls_of(rows[0])[0]
        h, w = cap["x_in"].shape[-2:]
        tensors = {
            "x_in": cap["x_in"].float().cpu(), "t": cap["t"].float().reshape(1).cpu(), "sigma": cap["sigma"].float().reshape(1).cpu(),
            "context": torch.cat([e.cross_attn.expand(b, *e.cross_attn.shape[1:]) for e in rows]).float().cpu(),
            "pooled": torch.cat([e.pooled.expand(b, -1) for e in rows]).float().cpu(),
            "time_ids": torch.cat([torch.as_tensor(e.extras["time_ids"]).reshape(-1, 6).expand(b, 6) for e in rows]).float().cpu(),
            "hint": hints.prepare(c.hint, w * 8, h * 8, c.resize).half().float().contiguous(),
        }
        for k, d in enumerate(cap["kwargs"]["down_block_additional_residuals"]):
            tensors[f"down.{k}"] = d.float().cpu().contiguous()
        tensors["mid"] = cap["kwargs"]["mid_block_additional_residual"].float().cpu().contiguous()
        save_file(tensors, str(self.out / "differential" / f"{name}.safetensors"))
        meta = {"family": c.family, "control_type": c.control_type, "strength": c.strength, "path": c.model["path"],
                "dtype": c.model["dtype"], "call": CAPTURE_CALL}
        (self.out / "differential" / f"{name}.json").write_text(json.dumps(meta, indent=1))
        print(f"    captured call {CAPTURE_CALL} (sigma {float(cap['sigma']):.4f}, t {float(cap['t']):.2f}) -> differential/{name}.*")

    def sampler_node(self) -> str:
        """The no-control render through the core Sampler node (proves the gate's loop is the core sampler)."""
        r = self.core.run("Sampler", {"model": (self.ck["model"], "Model<sdxl>"), "positive": (self.positive, "Conditioning<sdxl>"),
                                      "negative": (self.negative, "Conditioning<sdxl>"),
                                      "latent": (lx.LatentValue(samples=torch.zeros(1, 4, SIZE // 8, SIZE // 8), arch="sdxl"), "Latent<sdxl>"),
                                      "seed": SEED, "steps": self.req.steps, "cfg": self.req.cfg, "sampler": self.req.sampler,
                                      "scheduler": self.req.scheduler})
        return tensor_hash(r.outputs["latent"].samples)

    def run(self) -> None:
        self.load()
        if self.args.set == "canny":
            self.render("no control", [])
            for s in (0.5, 1.0):
                self.render(f"canny {s:g}", [self.control("canny", self.canny, s)])
            sheet([c for c, _ in self.cells], [lbl for _, lbl in self.cells], columns=3, cell=384).save(self.out / "contact-sheet.png")
            return
        print(f"== renders {SIZE}x{SIZE}, seed {SEED}, {self.req.sampler}/{self.req.scheduler} {self.req.steps} steps, cfg {self.req.cfg}")
        base = self.render("no control", [])
        node_hash = self.sampler_node()
        print(f"  core Sampler node, same inputs: latent {node_hash} -> {'identical' if node_hash == base.hash else 'DIFFERENT'} to the gate loop")
        s0 = self.render("canny 0", [self.control("canny", self.canny, 0.0)])
        print(f"  strength 0 vs no control: {s0.hash} vs {base.hash} -> {'identical' if s0.hash == base.hash else 'DIFFERENT'}")
        self.render("canny 0.5", [self.control("canny", self.canny, 0.5)])
        self.render("canny 1.0", [self.control("canny", self.canny, 1.0)], capture="canny")
        self.render("canny 1.0 window 0-0.5", [self.control("canny", self.canny, 1.0, (0.0, 0.5))])
        self.render("canny 1.0 window 0.5-1", [self.control("canny", self.canny, 1.0, (0.5, 1.0))])
        self.render("canny 1.0 positive only", [self.control("canny", self.canny, 1.0)], negative_too=False)
        left = torch.zeros(1, *self.canny.shape[1:3])
        left[:, :, : self.canny.shape[2] // 2] = 1.0  # left half of the frame (after the square crop: left 250 px of 1000)
        self.render("canny 1.0 mask left half", [self.control("canny", self.canny, 1.0, mask=left)])
        self.render("union canny", [self.control("union", self.canny, 1.0, control_type="canny")], capture="union-canny")
        self.render("union depth", [self.control("union", self.depth, 1.0, control_type="depth")])
        self.render("tile 0.6", [self.control("tile", self.photo, 0.6)])
        self.render("canny 0.7 + tile 0.6", [self.control("canny", self.canny, 0.7), self.control("tile", self.photo, 0.6)])
        sheet([c for c, _ in self.cells], [lbl for _, lbl in self.cells], columns=5, cell=384).save(self.out / "contact-sheet.png")
        print("== timing (median ms per step; peak VRAM allocated during sampling, resident weights included)")
        for label, r in self.timing:
            print(f"  {label:28s} {r.step_ms:7.1f} ms/step  {r.peak_vram / 2**30:6.2f} GiB  ControlNet forwards {r.forwards}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("ckpt", "canny-cn", "union-cn", "tile-cn", "photo", "depth", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--set", choices=["full", "canny"], default="full", help="canny: no control and canny 0.5 / 1 only")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--sampler", default="dpmpp_2m")
    ap.add_argument("--scheduler", default="karras")
    Gate(ap.parse_args()).run()


if __name__ == "__main__":
    main()
