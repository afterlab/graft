"""Image gate: every image node (except the tiled upscale, see `graft_core_dev.tiled_gate`) through the worker's own
executor, with the output written where the evidence goes.

    python -m graft_core_dev.image_gate --source <1024x1024 image> --luts <folder of .cube files> \
        --upscale-model <file> --out <evidence dir>

Sections: scale (every method), crop, composite (every blend, opacity, mask, out-of-bounds), LUT (before/after,
identity checks), colour adjust (stages, curve, identity), upscale model (whole image against tiles, tile sizes),
batches and lists, save (PNG chunk dump, round trip, other formats, path safety) and preview. Run under the GPU lock
(the upscale model and its out-of-memory section use the accelerator).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import graft as g
import torch
from graft_worker import _protocol as p
from PIL import Image

from graft_core_dev.image_gate_host import PLUGIN_ROOT, SinkHost, png_chunks, png_text, sheet, tensor_sheet
from graft_core.image.tensors import pil_to_tensor, to_pil


class Gate:
    def __init__(self, out: Path, source: Path, luts: Path, upscale_model: Path):
        self.out, self.source, self.luts, self.model_file = out, source, luts, upscale_model
        out.mkdir(parents=True, exist_ok=True)
        if torch.cuda.is_available():
            torch.cuda.init()  # the executor's peak-memory reset needs an initialised context (see the lane notes)
        self.host = SinkHost(PLUGIN_ROOT)
        from graft_core.image.load import load_frames  # after the host: node modules must register in manifest order

        self.image, _ = load_frames(source)
        self.src = g.ImageValue(self.image)

    def run(self, node: str, **inputs):
        t = time.time()
        r = self.host.run(node, inputs)
        print(f"  {node}: {int((time.time() - t) * 1000)} ms")
        return r

    def img(self, value) -> tuple[g.ImageValue, str]:
        return (value if isinstance(value, g.ImageValue) else g.ImageValue(value)), "Image"

    def keep(self, image: Image.Image, name: str) -> None:
        image.save(self.out / name)
        print(f"  wrote {name} {image.size}")

    # -- sections --

    def scale(self) -> None:
        print("== ImageScale")
        cells, labels = [], []
        for method in ("lanczos", "bicubic", "bilinear", "area", "nearest"):
            r = self.run("ImageScale", image=self.img(self.src), mode="to_size", width=256, height=0, method=method, factor=2.0, crop="none")
            t = r.outputs["image"].tensor
            print(f"    {method}: {tuple(t.shape)} range {t.min():.3f}..{t.max():.3f}")
            cells.append(to_pil(t[0]))
            labels.append(f"{method} 1024 -> {t.shape[2]}x{t.shape[1]}")
        r = self.run("ImageScale", image=self.img(self.src), mode="to_size", width=640, height=360, method="lanczos", factor=2.0, crop="center")
        cells.append(to_pil(r.outputs["image"].tensor[0]))
        labels.append("lanczos to 640x360, crop center")
        self.keep(sheet(cells, labels, columns=3, cell=420), "scale-methods.png")
        up = self.run("ImageScale", image=self.img(self.src), mode="by_factor", width=0, height=0, method="lanczos", factor=1.5, crop="none")
        print(f"    by_factor 1.5: {tuple(up.outputs['image'].tensor.shape)}")

    def crop(self) -> None:
        print("== ImageCrop")
        r = self.run("ImageCrop", image=self.img(self.src), x=300, y=200, width=400, height=300)
        t = r.outputs["image"].tensor
        want = self.image[:, 200:500, 300:700]
        print(f"    crop 400x300 at (300,200): shape {tuple(t.shape)}, equals the slice: {bool(torch.equal(t, want))}")
        r = self.run("ImageCrop", image=self.img(self.src), x=900, y=900, width=400, height=400)
        print(f"    crop past the edge is trimmed to {tuple(r.outputs['image'].tensor.shape)}")
        try:
            self.run("ImageCrop", image=self.img(self.src), x=2000, y=0, width=10, height=10)
        except Exception as exc:  # noqa: BLE001 - the worker's error is the evidence
            print(f"    start outside the image: refused ({self.host.why(exc)})")
        self.keep(to_pil(t[0]), "crop.png")

    def composite(self) -> None:
        print("== ImageComposite")
        h, w = self.image.shape[1:3]
        patch = self.image[:, 100:500, 100:500].flip(2)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 400), torch.linspace(-1, 1, 400), indexing="ij")
        disc = (1.0 - (xx**2 + yy**2).sqrt()).clamp(0, 1).pow(0.5)[None]
        cells, labels = [], []
        for blend in ("normal", "multiply", "screen", "overlay", "soft_light", "add", "difference", "lighten", "darken"):
            r = self.run("ImageComposite", destination=self.img(self.src), source=self.img(patch), x=312, y=312, mask=(g.MaskValue(disc), "Mask"),
                         blend=blend, opacity=0.85)
            cells.append(to_pil(r.outputs["image"].tensor[0]))
            labels.append(f"{blend}, opacity 0.85, round mask")
        self.keep(sheet(cells, labels, columns=3, cell=420), "composite-blends.png")
        r = self.run("ImageComposite", destination=self.img(self.src), source=self.img(patch), x=-250, y=w - 150, mask=None, blend="normal", opacity=1.0)
        t = r.outputs["image"].tensor
        print(f"    source partly outside both edges: shape {tuple(t.shape)}; untouched corner equal {bool(torch.equal(t[:, :100, w - 100 :], self.image[:, :100, w - 100 :]))}")
        r = self.run("ImageComposite", destination=self.img(self.src), source=self.img(patch), x=0, y=0, mask=None, blend="normal", opacity=0.0)
        print(f"    opacity 0 leaves the destination unchanged: {bool(torch.equal(r.outputs['image'].tensor, self.image))}")
        r = self.run("ImageComposite", destination=self.img(self.src), source=self.img(patch), x=2 * w, y=0, mask=None, blend="normal", opacity=1.0)
        print(f"    source entirely outside leaves it unchanged: {bool(torch.equal(r.outputs['image'].tensor, self.image))}")

    def lut(self) -> None:
        print("== ApplyLUT")
        cubes = sorted(self.luts.glob("*.cube"))
        picks = cubes[:: max(1, len(cubes) // 4)][:4]  # four LUTs spread over the folder
        cells, labels = [to_pil(self.image[0])], ["original"]
        for cube in picks:
            r = self.run("ApplyLUT", image=self.img(self.src), lut=self.host.model_file(cube, "lut", cube.stem), strength=1.0)
            t = r.outputs["image"].tensor
            cells.append(to_pil(t[0]))
            labels.append(f"{cube.stem}, strength 1")
            print(f"    {cube.stem}: mean abs change {float((t - self.image).abs().mean()):.4f}")
        cube = picks[0]
        half = self.run("ApplyLUT", image=self.img(self.src), lut=self.host.model_file(cube, "lut", cube.stem), strength=0.5).outputs["image"].tensor
        full = self.run("ApplyLUT", image=self.img(self.src), lut=self.host.model_file(cube, "lut", cube.stem), strength=1.0).outputs["image"].tensor
        zero = self.run("ApplyLUT", image=self.img(self.src), lut=self.host.model_file(cube, "lut", cube.stem), strength=0.0).outputs["image"].tensor
        cells.append(to_pil(half[0]))
        labels.append(f"{cube.stem}, strength 0.5")
        print(f"    strength 0 equals the input: {bool(torch.equal(zero, self.image))}; strength 0.5 is the midpoint within "
              f"{float((half - (self.image + full) / 2).abs().max()):.2e}")
        self.keep(sheet(cells, labels, columns=3, cell=420), "lut-before-after.png")
        scratch = self.out / "luts"
        scratch.mkdir(exist_ok=True)
        n = 17
        axis = [i / (n - 1) for i in range(n)]
        ident = scratch / "identity3d.cube"
        ident.write_text(f"TITLE \"identity\"\nLUT_3D_SIZE {n}\n" + "\n".join(f"{r:.6f} {gv:.6f} {b:.6f}" for b in axis for gv in axis for r in axis))
        swap = scratch / "red-blue-swap.cube"
        swap.write_text(f"LUT_3D_SIZE {n}\n" + "\n".join(f"{b:.6f} {gv:.6f} {r:.6f}" for b in axis for gv in axis for r in axis))
        one_d = scratch / "invert1d.cube"
        one_d.write_text("LUT_1D_SIZE 5\n" + "\n".join(f"{1 - i / 4:.4f} {1 - i / 4:.4f} {1 - i / 4:.4f}" for i in range(5)))
        domain = scratch / "domain.cube"
        domain.write_text("DOMAIN_MIN 0 0 0\nDOMAIN_MAX 0.5 0.5 0.5\nLUT_1D_SIZE 2\n0 0 0\n1 1 1\n")
        for f, expect in ((ident, "identity"), (swap, "red and blue swapped"), (one_d, "inverted (1-D, 5 points, linear)"), (domain, "domain 0..0.5 stretched to 0..1")):
            t = self.run("ApplyLUT", image=self.img(self.src), lut=self.host.model_file(f, "lut", f.stem), strength=1.0).outputs["image"].tensor
            ref = {"identity": self.image, "red and blue swapped": self.image.flip(3), "inverted (1-D, 5 points, linear)": 1 - self.image,
                   "domain 0..0.5 stretched to 0..1": (self.image * 2).clamp(0, 1)}[expect]
            print(f"    synthetic LUT {expect}: max |result - expected| = {float((t - ref).abs().max()):.2e}")
        for bad, text in (("size", "LUT_3D_SIZE 3\n0 0 0\n"), ("both", "LUT_1D_SIZE 2\nLUT_3D_SIZE 2\n0 0 0\n"), ("junk", "LUT_3D_SIZE 2\nx y z\n")):
            f = scratch / f"bad-{bad}.cube"
            f.write_text(text)
            try:
                self.run("ApplyLUT", image=self.img(self.src), lut=self.host.model_file(f, "lut"), strength=1.0)
            except Exception as exc:  # noqa: BLE001
                print(f"    malformed LUT ({bad}): refused ({self.host.why(exc)[:110]})")

    def color(self) -> None:
        print("== ColorAdjust")
        base = dict(exposure=0.0, brightness=0.0, contrast=1.0, saturation=1.0, gamma=1.0, hue=0.0, temperature=0.0, tint=0.0, curve="")
        same = self.run("ColorAdjust", image=self.img(self.src), **base).outputs["image"].tensor
        print(f"    defaults return the input bit for bit: {bool(torch.equal(same, self.image))}")
        cases = [("exposure +1", {"exposure": 1.0}), ("brightness +0.15", {"brightness": 0.15}), ("contrast 1.5", {"contrast": 1.5}),
                 ("saturation 0", {"saturation": 0.0}), ("saturation 1.8", {"saturation": 1.8}), ("gamma 1.8", {"gamma": 1.8}),
                 ("hue +90", {"hue": 90.0}), ("temperature +0.6", {"temperature": 0.6}), ("tint +0.6", {"tint": 0.6}),
                 ("temperature -0.6", {"temperature": -0.6}),
                 ("S curve", {"curve": "[[0,0],[0.25,0.12],[0.75,0.88],[1,1]]"}),
                 ("per channel curve", {"curve": json.dumps({"r": [[0, 0], [0.5, 0.65], [1, 1]], "b": [[0, 0.1], [1, 0.85]]})})]
        cells, labels = [to_pil(self.image[0])], ["original"]
        for label, kw in cases:
            t = self.run("ColorAdjust", image=self.img(self.src), **{**base, **kw}).outputs["image"].tensor
            cells.append(to_pil(t[0]))
            labels.append(label)
        gray = self.run("ColorAdjust", image=self.img(self.src), **{**base, "saturation": 0.0}).outputs["image"].tensor
        print(f"    saturation 0 leaves equal channels: max channel spread {float((gray.max(-1).values - gray.min(-1).values).max()):.2e}")
        luma = lambda t: (t * torch.tensor([0.2126, 0.7152, 0.0722])).sum(-1)  # noqa: E731
        hue = self.run("ColorAdjust", image=self.img(self.src), **{**base, "hue": 120.0}).outputs["image"].tensor
        print(f"    hue rotation keeps luma: max change {float((luma(hue) - luma(self.image)).abs().max()):.3f} (clipping only)")
        ident = self.run("ColorAdjust", image=self.img(self.src), **{**base, "curve": "[[0,0],[1,1]]"}).outputs["image"].tensor
        print(f"    straight-line curve: max change {float((ident - self.image).abs().max()):.2e}")
        for bad in ("[[0,0]]", "not json", "[[0,0],[0,1]]", "[[0,0],[2,1]]"):
            try:
                self.run("ColorAdjust", image=self.img(self.src), **{**base, "curve": bad})
            except Exception as exc:  # noqa: BLE001
                print(f"    curve {bad!r}: refused ({self.host.why(exc)[:90]})")
        self.keep(sheet(cells, labels, columns=4, cell=360), "color-adjust.png")

    def upscale(self) -> None:
        print("== LoadUpscaleModel and UpscaleWithModel")
        r = self.run("LoadUpscaleModel", file=self.host.model_file(self.model_file, "upscale"))
        model = r.outputs["upscale_model"]
        print(f"    loaded {model.name}: {len(model.state)} tensors, sha256 {model.sha256[:12]}")
        small = g.ImageValue(self.image[:, :512, :512].contiguous())
        outs = {}
        for tile, overlap in ((0, 0), (192, 32), (128, 16), (128, 0)):
            t = time.time()
            res = self.run("UpscaleWithModel", upscale_model=(model, "Opaque<graft.core.upscale_model>"), image=self.img(small), tile_size=tile, overlap=overlap)
            outs[(tile, overlap)] = res.outputs["image"].tensor
            print(f"    tile {tile} overlap {overlap}: {tuple(outs[(tile, overlap)].shape)} in {time.time() - t:.2f} s, "
                  f"{len(res.progress)} progress reports, peak VRAM {res.peak_vram_bytes}")
        whole = outs[(0, 0)]
        for key in ((192, 32), (128, 16), (128, 0)):
            d = (outs[key] - whole).abs()
            print(f"    tile {key[0]} overlap {key[1]} vs whole image: max {float(d.max()):.4f}, mean {float(d.mean()):.5f}")
        cells = [to_pil(whole[0]), to_pil(outs[(192, 32)][0]), to_pil(outs[(128, 0)][0])]
        crop = lambda t: to_pil(t[0, 380:644, 380:644])  # noqa: E731
        self.keep(sheet(cells + [crop(whole), crop(outs[(192, 32)]), crop(outs[(128, 0)])],
                        ["whole image x2", "tiles 192 / overlap 32", "tiles 128 / overlap 0",
                         "whole, tile-corner crop", "overlap 32, same crop", "overlap 0, same crop"], columns=3, cell=420), "upscale-model.png")
        nearest = self.run("ImageScale", image=self.img(small), mode="by_factor", width=0, height=0, method="lanczos", factor=2.0, crop="none").outputs["image"].tensor
        print(f"    model x2 vs Lanczos x2: mean abs difference {float((whole - nearest).abs().mean()):.4f}")

    def oom(self) -> None:
        print("== out-of-memory fallback of UpscaleWithModel")
        if not torch.cuda.is_available():
            print("    no accelerator; skipped")
            return
        model = self.run("LoadUpscaleModel", file=self.host.model_file(self.model_file, "upscale")).outputs["upscale_model"]
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(0.45e9 / total)
        try:
            r = self.run("UpscaleWithModel", upscale_model=(model, "Opaque<graft.core.upscale_model>"), image=self.img(self.src), tile_size=0, overlap=0)
        finally:
            torch.cuda.set_per_process_memory_fraction(1.0)
        notes = [line for line in r.logs if "out of memory" in line]
        print(f"    with the process limited to 0.45 GB the whole-image run failed {len(notes)} time(s) and finished: {tuple(r.outputs['image'].tensor.shape)}")
        for line in notes:
            print(f"      {line}")

    def batches(self) -> None:
        print("== ImageBatch, BatchToList, ListToBatch")
        a = g.ImageValue(self.image[:, :256, :256].contiguous())
        b = g.ImageValue(self.image[:, 256:640, 256:640].contiguous())
        joined = self.host.run("ImageBatch", {"items": p.ValueDesc(ty="List<Image>", repr=p.ValueReprList(items=[self.host.resident(a, "Image"), self.host.resident(b, "Image")]))})
        t = joined.outputs["image"].tensor
        print(f"    ImageBatch of 256x256 and 384x384: {tuple(t.shape)} (second resized to the first)")
        lst = self.run("BatchToList", batch=self.img(t)).outputs["items"]
        print(f"    BatchToList: {len(lst)} items of {tuple(lst[0].tensor.shape)}")
        back = self.host.run("ListToBatch", {"items": p.ValueDesc(ty="List<Image>", repr=p.ValueReprList(items=[self.host.resident(v, "Image") for v in lst]))}).outputs["batch"]
        print(f"    ListToBatch restores the batch exactly: {bool(torch.equal(back.tensor, t))}")
        masks = g.MaskValue(torch.rand(3, 8, 8))
        ml = self.run("BatchToList", batch=(masks, "Mask")).outputs["items"]
        mb = self.host.run("ListToBatch", {"items": p.ValueDesc(ty="List<Mask>", repr=p.ValueReprList(items=[self.host.resident(v, "Mask") for v in ml]))}).outputs["batch"]
        print(f"    masks: {len(ml)} items, round trip exact {bool(torch.equal(mb.tensor, masks.tensor))}")
        lat = g.LatentValue(samples=torch.randn(2, 4, 8, 8), arch="sdxl")
        ll = self.run("BatchToList", batch=(lat, "Latent<sdxl>")).outputs["items"]
        lb = self.host.run("ListToBatch", {"items": p.ValueDesc(ty="List<Latent<sdxl>>", repr=p.ValueReprList(items=[self.host.resident(v, "Latent<sdxl>") for v in ll]))}).outputs["batch"]
        print(f"    latents: {len(ll)} items, round trip exact {bool(torch.equal(lb.samples, lat.samples))}")

    def save(self) -> None:
        print("== SaveImage and PreviewImage")
        examples = sorted((PLUGIN_ROOT.parents[2] / "docs" / "contracts" / "examples").glob("*.json"))
        graph = examples[0].read_text(encoding="utf-8")
        manifest = json.dumps({"format": "graft.manifest", "version": 1, "seeds": {"sampler": 1234}, "models": [{"name": "example-checkpoint.safetensors", "sha256": "0" * 64}],
                               "plugins": [{"name": "graft.core", "version": "0.1.0"}], "outputs": []})
        folder = self.out / "saved"
        folder.mkdir(exist_ok=True)
        sink = p.SinkCtx(filename_prefix="saveimage", graph_json=graph, manifest_json=manifest, output_dir=str(folder))
        pair = g.ImageValue(torch.cat([self.image[:, :320, :320], self.image[:, 320:640, 320:640]]))
        r = self.host.run("SaveImage", {"images": (pair, "Image"), "filename_prefix": "graft/out", "format": "png", "quality": 95}, sink=sink)
        files = r.outputs["files"]
        for f in files:
            print(f"    wrote {f.path.relative_to(folder)} {Image.open(f.path).size}")
        again = self.host.run("SaveImage", {"images": (pair, "Image"), "filename_prefix": "graft/out", "format": "png", "quality": 95}, sink=sink).outputs["files"]
        print(f"    second run continues the numbering: {[f.path.name for f in again]}")
        first = files[0].path
        print(f"    chunk dump of {first.name}:")
        for kind, length, note in png_chunks(first):
            print(f"      {kind:5s} {length:7d} B  {note}")
        same = png_text(first, "graft.manifest") == manifest and png_text(first, "graft.graph") == graph
        print(f"    embedded manifest and graph equal what the sink gave: {same}")
        pixels = pil_to_tensor(Image.open(first))
        print(f"    PNG pixels equal the input to 8 bit: max error {float((pixels - pair.tensor[0]).abs().max()):.5f} (1/255 = {1 / 255:.5f})")
        for fmt in ("webp", "jpeg"):
            gv = self.host.run("SaveImage", {"images": (pair, "Image"), "filename_prefix": "other", "format": fmt, "quality": 90}, sink=sink).outputs["files"][0]
            print(f"    {fmt}: {gv.path.name} {gv.path.stat().st_size} B, {Image.open(gv.path).format} {Image.open(gv.path).size}")
        for evil in ("../../escape", "/tmp/abs", "a/../../b", "..", ""):
            gv = self.host.run("SaveImage", {"images": (pair, "Image"), "filename_prefix": evil, "format": "png", "quality": 95}, sink=sink).outputs["files"][0]
            inside = folder.resolve() in gv.path.resolve().parents
            print(f"    prefix {evil!r} -> {gv.path.relative_to(folder)} (inside the output folder: {inside})")
        pv = self.host.run("PreviewImage", {"images": (pair, "Image")}).outputs["files"]
        print(f"    PreviewImage: {[(f.path.name, *Image.open(f.path).size) for f in pv]}; text chunks: "
              f"{[c[0] for c in png_chunks(pv[0].path) if c[0] == 'iTXt']}")
        loaded = self.host.run("LoadImage", {"file": self.host.file(first), "mask_file": None})
        print(f"    LoadImage on the saved PNG: image {tuple(loaded.outputs['image'].tensor.shape)}, mask {tuple(loaded.outputs['mask'].tensor.shape)}, "
              f"mask sum {float(loaded.outputs['mask'].tensor.sum())}")
        rgba = Image.open(first).convert("RGBA")
        a = Image.new("L", rgba.size, 255)
        a.paste(0, (40, 40, 140, 140))
        rgba.putalpha(a)
        rgba_path = self.out / "rgba-input.png"
        rgba.save(rgba_path)
        painted = Image.new("L", rgba.size, 0)
        painted.paste(255, (200, 100, 300, 200))
        mask_path = self.out / "painted-mask.png"
        painted.save(mask_path)
        from_alpha = self.host.run("LoadImage", {"file": self.host.file(rgba_path), "mask_file": None}).outputs["mask"].tensor
        from_paint = self.host.run("LoadImage", {"file": self.host.file(rgba_path), "mask_file": self.host.file(mask_path)}).outputs["mask"].tensor
        print(f"    mask from alpha: {int(from_alpha.sum())} px selected (transparent square 100x100 = 10000); "
              f"from a painted mask file: {int(from_paint.sum())} px (painted 100x100 = 10000)")
        self.keep(tensor_sheet([pair.tensor[0], from_alpha[0, ..., None].expand(-1, -1, 3), from_paint[0, ..., None].expand(-1, -1, 3)],
                               ["saved image", "mask from the image alpha", "mask from the painted file"], columns=3, cell=320), "load-masks.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--luts", type=Path, required=True)
    ap.add_argument("--upscale-model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="scale,crop,composite,lut,color,upscale,oom,batches,save")
    args = ap.parse_args()
    gate = Gate(args.out, args.source, args.luts, args.upscale_model)
    for name in args.only.split(","):
        getattr(gate, name)()


if __name__ == "__main__":
    main()
