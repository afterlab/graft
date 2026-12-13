"""Gate sections after detection: split, masks, crop and stitch, opaque bundles, loading safety, the face detailer."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import graft as g
import torch
from graft_core_dev.image_gate_host import SinkHost
from graft_core.image.tensors import to_pil
from graft_worker.context import TaskContext
from PIL import Image

from graft_detect_dev.gate_graph import GraphRun
from graft_detect_dev.gate_paths import SUBGRAPH
from graft_detect_dev.gate_view import grid, overlay

DET = "Opaque<graft.detect.detections>"
CROP = "Opaque<graft.core.crop>"


class LoudSiLU(torch.nn.SiLU):
    """A layer class outside the loader's allowlist, so a file that holds it can only be read with approval."""


class Evil:
    def __reduce__(self):
        return (print, ("the checkpoint ran code",))


class MoreSections:
    def face_masks(self):
        """One mask per refined face, left to right (SplitDetections)."""
        if self._face_masks is None:
            self._face_masks = self.run(self.detect, "SplitDetections", detections=(self.refined, DET), order="left_to_right", limit=0)["masks"]
        return self._face_masks

    def split_section(self) -> None:
        print("== SplitDetections")
        for order in ("left_to_right", "area", "confidence"):
            masks = self.run(self.detect, "SplitDetections", detections=(self.refined, DET), order=order, limit=0)["masks"]
            centres = [round(float((m.tensor[0].sum(0) * torch.arange(m.tensor.shape[2])).sum() / m.tensor.sum())) for m in masks]
            print(f"  {order}: {len(masks)} mask(s), centre x {centres}, areas {[int(m.tensor.sum()) for m in masks]}")
        two = self.run(self.detect, "SplitDetections", detections=(self.refined, DET), order="confidence", limit=2)["masks"]
        none = self.run(self.detect, "SplitDetections", detections=(self.refined.select([]), DET), order="area", limit=0)["masks"]
        print(f"  limit=2 -> {len(two)} mask(s); empty detections -> {len(none)} mask(s)")
        masks = self.face_masks()
        frame = self.source[0]
        cells = [overlay(frame, m.tensor) for m in masks]
        self.keep(grid(cells, [f"mask {i} (left to right)" for i in range(len(cells))], columns=3, width=400), "split.png")

    def masks_section(self) -> None:
        print("== MaskGrow / MaskFeather")
        base = self.face_masks()[1].tensor
        mv = (g.MaskValue(base), "Mask")
        cells, labels = [], []
        variants = [("original", None), ("grow 16 tapered", ("MaskGrow", dict(pixels=16, tapered=True))), ("grow 16 square", ("MaskGrow", dict(pixels=16, tapered=False))),
                    ("shrink 12", ("MaskGrow", dict(pixels=-12, tapered=True))), ("feather 16", ("MaskFeather", dict(radius=16))),
                    ("grow 16 + feather 16", None)]
        for label, spec in variants:
            if label == "original":
                out = base
            elif label.startswith("grow 16 +"):
                grown = self.run(self.core, "MaskGrow", mask=mv, pixels=16, tapered=True)["mask"]
                out = self.run(self.core, "MaskFeather", mask=(grown, "Mask"), radius=16)["mask"].tensor
            else:
                out = self.run(self.core, spec[0], mask=mv, **spec[1])["mask"].tensor
            print(f"  {label}: area {float(out.sum()):.0f}, max {float(out.max()):.2f}, soft pixels {int(((out > 0.01) & (out < 0.99)).sum())}")
            ys, xs = torch.nonzero(base[0] > 0.5)[:, 0], torch.nonzero(base[0] > 0.5)[:, 1]
            y0, y1, x0, x1 = max(0, int(ys.min()) - 60), int(ys.max()) + 60, max(0, int(xs.min()) - 60), int(xs.max()) + 60
            cells.append(to_pil(out[0, y0:y1, x0:x1, None].expand(-1, -1, 3)))
            labels.append(label)
        self.keep(grid(cells, labels, columns=3, width=320), "masks-grow-feather.png")
        full = self.run(self.core, "MaskGrow", mask=(g.MaskValue(torch.ones(1, 40, 40)), "Mask"), pixels=30, tapered=True)["mask"].tensor
        print(f"  a full mask stays full when grown at the border: min {float(full.min()):.2f}")

    def crop_section(self) -> None:
        print("== CropToMask / StitchCrops")
        img = self.src()
        crops, cropped, cmasks, regions = [], [], [], []
        for i, m in enumerate(self.face_masks()):
            grown = self.run(self.core, "MaskGrow", mask=(m, "Mask"), pixels=8, tapered=True)["mask"]
            r = self.run(self.core, "CropToMask", image=img, mask=(grown, "Mask"), padding=32, target_side=512, multiple_of=8)
            reg = r["crop"]
            print(f"  face {i}: region {reg.width}x{reg.height} at ({reg.x}, {reg.y}) -> {reg.out_width}x{reg.out_height}")
            cropped.append(r["image"])
            cmasks.append(r["mask"])
            regions.append(reg)
        sheet_cells = [to_pil(c.tensor[0]) for c in cropped] + [to_pil(c.tensor[0][..., None].expand(-1, -1, 3)) for c in cmasks]
        self.keep(grid(sheet_cells, [f"crop {i}" for i in range(3)] + [f"crop mask {i}" for i in range(3)], columns=3, width=300), "crops.png")
        stitched = {}
        for feather in (0, 16, 48):
            tint = [g.ImageValue(torch.stack([c.tensor[..., 0] * 0.3, c.tensor[..., 1] * 0.3, c.tensor[..., 2]], -1)) for c in cropped]
            r = self.run(self.core, "StitchCrops", base=img, images=[(t, "Image") for t in tint], masks=[(m, "Mask") for m in cmasks],
                         crops=[(grown, CROP) for grown in regions], feather=feather)
            stitched[feather] = r["image"].tensor
        ident = self.run(self.core, "StitchCrops", base=img, images=[(c, "Image") for c in cropped], masks=[(m, "Mask") for m in cmasks],
                         crops=[(grown, CROP) for grown in regions], feather=16)["image"].tensor
        d = (ident - self.source).abs()
        print(f"  unmodified crops stitched back: mean abs difference {float(d.mean()):.5f}, max {float(d.max()):.3f}, outside every region exactly equal: "
              f"{bool(torch.equal(ident[:, :60, :60], self.source[:, :60, :60]))}")
        cells = [to_pil(stitched[f][0]) for f in (0, 16, 48)]
        self.keep(grid(cells, ["blue tint, feather 0", "feather 16", "feather 48"], columns=3, width=480), "stitch-feather.png")
        empty = self.run(self.core, "StitchCrops", base=img, images=p_empty("List<Image>"), masks=p_empty("List<Mask>"), crops=p_empty(f"List<{CROP}>"), feather=16)["image"].tensor
        print(f"  empty lists leave the base unchanged: {bool(torch.equal(empty, self.source))}")
        try:
            self.run(self.core, "CropToMask", image=img, mask=(g.MaskValue(torch.zeros(1, *self.source.shape[1:3])), "Mask"), padding=8, target_side=256, multiple_of=8)
        except Exception as exc:  # noqa: BLE001
            print(f"  empty mask refused: {SinkHost.why(exc)}")
        self.regions, self.cropped, self.cmasks = regions, cropped, cmasks

    def bundle_section(self) -> None:
        print("== opaque bundles")
        from graft import opaque_registry as reg

        for name, value in (("detections (with masks)", self.refined), ("crop region", self.regions[0])):
            b = reg.to_bundle(value)
            back = reg.from_bundle(b.kind, b.tensors, b.meta)
            same = (back.__dict__.keys() == value.__dict__.keys()) and all(
                torch.equal(getattr(back, k), getattr(value, k)) if isinstance(getattr(value, k), torch.Tensor) else getattr(back, k) == getattr(value, k)
                for k in value.__dict__)
            print(f"  {name}: kind {b.kind}, tensors {sorted((k, list(v.shape), str(v.dtype)) for k, v in b.tensors.items())}, meta keys {sorted(b.meta)}, round trip equal: {same}")

    def safety_section(self) -> None:
        print("== loading safety")
        work = Path(tempfile.mkdtemp(prefix="n8-safety-"))
        src = self.det_dir / "bbox" / "face_yolov8n.pt"
        from graft_detect.safe_load import load_checkpoint

        class Ctx:
            log = __import__("logging").getLogger("n8")

        ckpt = load_checkpoint(Ctx(), g.ModelFileRef(path=src, sha256=None, name=src.name, kind="detector", arch=None), src)
        net = ckpt.get("ema") or ckpt["model"]
        net.model[0].act = LoudSiLU()
        custom = work / "custom-layer.pt"
        torch.save({"model": net}, custom)
        evil = work / "evil.pt"
        torch.save({"model": Evil()}, evil)
        for label, path in (("a layer class outside the allowlist", custom), ("a pickle that calls print", evil)):
            try:
                self.run(self.detect, "Detect", image=self.src(), model=self.model("detector", path), threshold=0.5, labels="", max_detections=5)
                print(f"  {label}: LOADED (unexpected)")
            except Exception as exc:  # noqa: BLE001
                print(f"  {label}, not approved: refused: {SinkHost.why(exc)[:230]}")
        TaskContext.approved_models = frozenset({"custom-layer.pt"})
        try:
            o = self.run(self.detect, "Detect", image=self.src(), model=self.model("detector", custom), threshold=0.5, labels="", max_detections=5)
            print(f"  custom layer file with approved_models granting its name: loaded, {len(o['detections'])} face(s) found")
            try:
                self.run(self.detect, "Detect", image=self.src(), model=self.model("detector", evil), threshold=0.5, labels="", max_detections=5)
            except Exception as exc:  # noqa: BLE001
                print(f"  the other file stays refused (approval is per file): {SinkHost.why(exc)[:100]}")
        finally:
            del TaskContext.approved_models

    def detailer_section(self) -> None:
        print("== FaceDetailer subgraph (the shipped file, node by node)")
        c = self.core
        pos = self.run(c, "TextEncodeSDXL", clip=(self.checkpoint()["clip"], "Clip<sdxl>"), text="3girls, multiple girls, detailed face, beautiful detailed eyes, looking at viewer, smile, masterpiece, best quality")
        neg = self.run(c, "TextEncodeSDXL", clip=(self.checkpoint()["clip"], "Clip<sdxl>"), text="lowres, bad anatomy, worst quality, low quality, blurry")
        bound = {
            "image": g.ImageValue(self.source), "model": self.checkpoint()["model"], "positive": pos["conditioning"], "negative": neg["conditioning"],
            "vae": self.checkpoint()["vae"], "detector": self.model("detector", self.det_dir / "bbox" / "face_yolov8m.pt"),
            "sam": self.model("sam", self.sam_file), "seed": 777, "steps": 24, "cfg": 5.5, "denoise": 0.45, "grow": 12, "feather": 24,
        }
        defaults = {"sampler": "dpmpp_2m", "scheduler": "karras", "padding": 48, "target_side": 1024, "threshold": 0.5}
        bound.update(defaults)
        run = GraphRun(SUBGRAPH, {"graft.core": c, "graft.detect": self.detect}, self.manifests, "sdxl")
        t = time.time()
        out = run.run(bound)
        print("  " + "\n  ".join(run.log))
        print(f"  whole subgraph in {time.time() - t:.1f} s")
        after = out["image"].tensor
        mask = out["mask"].tensor
        d = (after - self.source).abs().amax(-1)
        print(f"  changed pixels (any channel > 1/255): {int((d > 1 / 255).sum())} of {d.numel()}; changed fraction inside union mask grown 12 px: "
              f"{float(((d > 1 / 255) & (mask[0] > 0.5)).sum() / max(1, (d > 1 / 255).sum())):.2f}")
        to_pil(after[0]).save(self.out / "detailer-after.png")
        diff = (d[0] * 8).clamp(0, 1)[..., None].expand(-1, -1, 3)
        cells = [to_pil(self.source[0]), to_pil(after[0]), overlay(self.source[0], mask), to_pil(diff)]
        self.keep(grid(cells, ["before", "after", "face mask (output)", "difference x8"], columns=2, width=600), "detailer.png")
        zooms = []
        labels = []
        for i, reg in enumerate(self.regions):
            box = (reg.x, reg.y, reg.x + reg.width, reg.y + reg.height)
            zooms += [to_pil(self.source[0]).crop(box).resize((384, 384), Image.Resampling.LANCZOS), to_pil(after[0]).crop(box).resize((384, 384), Image.Resampling.LANCZOS)]
            labels += [f"face {i} before", f"face {i} after"]
        self.keep(grid(zooms, labels, columns=2, width=384), "detailer-faces.png")


def p_empty(ty: str):
    from graft_worker import _protocol as p

    return p.ValueDesc(ty=ty, repr=p.ValueReprList(items=[]))
