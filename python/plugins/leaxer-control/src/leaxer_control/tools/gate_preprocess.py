"""CT2 gate: the preprocessors on real images through the worker's executor (in-process node host).

    flock "$LEAXER_GPU_LOCK" python -m leaxer_control.tools.gate_preprocess --depth <depth.safetensors> \\
        --lineart <lineart.pth> --lineart-coarse <lineart-coarse.pth> --hed <hed.pth> --det <detector.onnx> \\
        --pose <pose.onnx> --images <a.jpg> <b.jpg> <c.png> --out <evidence dir> [--only canny,depth,lineart,softedge,tile,openpose]

For every preprocessor and image it runs the node on the CPU and on the GPU (a first run that includes the model
load, then a warm one), prints the timings and writes one contact sheet per preprocessor (input, map on the GPU,
map on the CPU). OpenPose also writes its keypoint JSON; a device without a provider is reported, not faked.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import leaxer as lx
import numpy as np
import torch
from leaxer_worker import _protocol as p
from PIL import Image, ImageDraw

from leaxer_core.tools.node_harness import NodeHost

PLUGIN_ROOT = Path(__file__).resolve().parents[3]
TILE = 360


def model_file(path: Path, kind: str = "annotator") -> p.ValueDesc:
    return p.ValueDesc(ty=f"ModelFile<{kind}>", repr=p.ValueReprInline(value={"path": str(path), "name": path.name, "kind": kind}))


def load_image(path: Path) -> lx.ImageValue:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return lx.ImageValue(torch.from_numpy(arr.copy()).float().div_(255.0)[None])


def pil_of(value: lx.ImageValue) -> Image.Image:
    return Image.fromarray((value.tensor[0].clamp(0, 1) * 255).round().to(torch.uint8).numpy(), "RGB")


def sheet(rows: list[tuple[str, list[tuple[str, Image.Image]]]], out: Path) -> None:
    """One row per image, one labelled column per picture, every tile fitted into TILE x TILE."""
    cols = max(len(r[1]) for r in rows)
    canvas = Image.new("RGB", (cols * (TILE + 6) + 6, len(rows) * (TILE + 24) + 6), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for y, (_, pics) in enumerate(rows):
        for x, (label, img) in enumerate(pics):
            t = img.copy()
            t.thumbnail((TILE, TILE))
            ox, oy = 6 + x * (TILE + 6), 6 + y * (TILE + 24)
            canvas.paste(t, (ox + (TILE - t.width) // 2, oy + 16 + (TILE - t.height) // 2))
            draw.text((ox, oy), label, fill=(230, 230, 230))
    canvas.save(out)


class Gate:
    def __init__(self, args: argparse.Namespace):
        self.args, self.out = args, Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.host = NodeHost(PLUGIN_ROOT)
        self.files = {k: Path(getattr(args, k)) for k in ("depth", "lineart", "lineart_coarse", "hed", "det", "pose")}
        self.images = [(Path(i).stem, load_image(Path(i))) for i in args.images]

    def timed(self, node: str, inputs: dict[str, Any], device: str):
        t0 = time.perf_counter()
        try:
            run = self.host.run(node, {**inputs, "device": device})
        except Exception as exc:  # noqa: BLE001 - reported per device
            print(f"    {device:>4}: FAILED {str(exc)[:200]}")
            return None, None
        if device == "gpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        return run, (time.perf_counter() - t0) * 1000.0

    def both(self, label: str, node: str, extra: dict[str, Any], keep: dict[str, Any] | None = None) -> None:
        print(f"== {label} ({node})")
        rows = []
        for name, img in self.images:
            h, w = img.tensor.shape[1:3]
            base = {"image": (img, "Image"), **extra}
            pics: list[tuple[str, Image.Image]] = [(f"{name} {w}x{h}", pil_of(img))]
            for device in ("gpu", "cpu"):
                first, ms1 = self.timed(node, base, device)
                warm, ms2 = self.timed(node, base, device) if first else (None, None)
                if first is None:
                    continue
                m = warm.outputs["map"]
                arr = m.tensor
                print(f"  {name} {w}x{h} {device:>4}: first {ms1:7.0f} ms (node {first.ms} ms), warm {ms2:7.0f} ms (node {warm.ms} ms); "
                      f"map {tuple(arr.shape)} mean {float(arr.mean()):.4f} min {float(arr.min()):.2f} max {float(arr.max()):.2f}; "
                      f"peak vram {warm.peak_vram_bytes}")
                pics.append((f"map {device} {ms2:.0f} ms", pil_of(m)))
                if keep is not None and device == "gpu":
                    keep[name] = warm.outputs
            rows.append((name, pics))
        sheet(rows, self.out / f"{label}-sheet.png")

    def run(self) -> None:
        only = set(self.args.only.split(",")) if self.args.only else None

        def on(n: str) -> bool:
            return only is None or n in only

        if on("canny"):
            self.both("canny", "Canny", {"low": 100, "high": 200, "resolution": 1024})
        if on("depth"):
            self.both("depth", "DepthMap", {"model": model_file(self.files["depth"]), "resolution": 1024})
        if on("lineart"):
            self.both("lineart", "Lineart", {"model": model_file(self.files["lineart"]), "invert": True, "resolution": 1024})
            self.both("lineart-coarse", "Lineart", {"model": model_file(self.files["lineart_coarse"]), "invert": True, "resolution": 1024})
        if on("softedge"):
            self.both("softedge-safe", "SoftEdge", {"model": model_file(self.files["hed"]), "safe": True, "resolution": 1024})
            self.both("softedge-raw", "SoftEdge", {"model": model_file(self.files["hed"]), "safe": False, "resolution": 1024})
        if on("tile"):
            self.both("tile", "TileResample", {"downscale": 4.0, "blur": 2.0, "resolution": 1024})
        if on("openpose"):
            keep: dict[str, Any] = {}
            self.both("openpose", "OpenPose", {"detector": model_file(self.files["det"]), "pose": model_file(self.files["pose"]),
                                               "body": True, "hands": True, "face": True, "resolution": 1024}, keep)
            for name, outputs in keep.items():
                doc = json.loads(outputs["keypoints"])
                (self.out / f"openpose-{name}.json").write_text(json.dumps(doc, indent=1))
                print(f"  keypoints {name}: {len(doc['people'])} people, canvas {doc['canvas_width']}x{doc['canvas_height']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("depth", "lineart", "lineart-coarse", "hed", "det", "pose"):
        ap.add_argument(f"--{name}", required=True, help="annotator file: depth = the Hugging Face layout weights, lineart / hed = state dicts, det / pose = ONNX")
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    Gate(ap.parse_args()).run()


if __name__ == "__main__":
    main()
