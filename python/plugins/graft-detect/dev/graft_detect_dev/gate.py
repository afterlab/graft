"""N8 gate: the detection, mask and detailing nodes through the worker's own executor, with the evidence written
where it can be looked at.

    python -m graft_detect_dev.gate --checkpoint <sdxl file> --detectors <ultralytics folder> --sam <file> --out <dir>

Sections: source (a multi-face SDXL render), detect (box and segmentation detectors, threshold, label filter, limit),
sam, split, masks (grow, feather), crop (crop, stitch round trip, empty mask), bundle (opaque round trip), safety
(pickles that hold more than weights and network layers are refused), detailer (the FaceDetailer subgraph file run node by node: before and after).
Run under the GPU lock.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import graft as g
import torch
from graft_core_dev.image_gate_host import SinkHost
from graft_core.toolkit.images import pil_to_tensor, to_pil
from PIL import Image

from graft_detect_dev.gate_more import MoreSections
from graft_detect_dev.gate_paths import CORE_ROOT, DETECT_ROOT
from graft_detect_dev.gate_view import grid, overlay

PROMPT = "3girls, multiple girls, upper body, group photo, looking at viewer, smile, school uniform, classroom, masterpiece, best quality"
NEGATIVE = "lowres, bad anatomy, bad hands, text, watermark, worst quality, low quality, blurry, extra faces"


class Gate(MoreSections):
    def __init__(self, args: argparse.Namespace):
        self.a = args
        args.skip = [s for s in args.skip.split(",") if s] if isinstance(args.skip, str) else args.skip
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        if torch.cuda.is_available():
            torch.cuda.init()
        self.core = SinkHost(CORE_ROOT)
        self.detect = SinkHost(DETECT_ROOT)
        self.manifests = {"graft.core": json.loads((CORE_ROOT / "graft-plugin.json").read_text()),
                          "graft.detect": json.loads((DETECT_ROOT / "graft-plugin.json").read_text())}
        self.det_dir, self.sam_file = Path(args.detectors), Path(args.sam)
        self.source: torch.Tensor | None = None
        self.ck = None
        self._face_masks = None

    # -- helpers --

    def model(self, kind: str, path: Path):
        return SinkHost.model_file(path, kind)

    def keep(self, image: Image.Image, name: str) -> None:
        image.save(self.out / name)
        print(f"  wrote {name} {image.size}")

    def run(self, host: SinkHost, node: str, **inputs):
        t = time.time()
        r = host.run(node, inputs)
        print(f"  {node}: {int((time.time() - t) * 1000)} ms" + "".join(f"\n    log: {line}" for line in r.logs[-2:]))
        return r.outputs

    def img(self, t: torch.Tensor):
        return (g.ImageValue(t), "Image")

    # -- sections --

    def make_source(self) -> None:
        print("== source: a multi-face SDXL render")
        target = self.out / "source.png"
        if target.exists():
            self.source = pil_to_tensor(Image.open(target))[None]
            print("  reused source.png")
            return
        c = self.core
        ck = self.checkpoint()
        pos = self.run(c, "TextEncodeSDXL", clip=(ck["clip"], "Clip<sdxl>"), text=PROMPT)
        neg = self.run(c, "TextEncodeSDXL", clip=(ck["clip"], "Clip<sdxl>"), text=NEGATIVE)
        empty = self.run(c, "EmptyLatent", arch="sdxl", preset="custom", width=1216, height=832)
        s = self.run(c, "Sampler", model=(ck["model"], "Model<sdxl>"), positive=(pos["conditioning"], "Conditioning<sdxl>"),
                     negative=(neg["conditioning"], "Conditioning<sdxl>"), latent=(empty["latent"], "Latent<sdxl>"), seed=4242,
                     steps=24, cfg=5.5, sampler="dpmpp_2m", scheduler="karras")
        dec = self.run(c, "VAEDecode", vae=(ck["vae"], "Vae<sdxl>"), latent=(s["latent"], "Latent<sdxl>"))
        self.source = dec["image"].tensor
        to_pil(self.source[0]).save(target)

    def checkpoint(self):
        if self.ck is None:
            self.ck = self.run(self.core, "LoadCheckpoint", ckpt=self.model("checkpoint", Path(self.a.checkpoint)))
        return self.ck

    def src(self):
        return self.img(self.source)

    def detect_section(self) -> dict[str, Any]:
        print("== Detect")
        face = self.model("detector", self.det_dir / "bbox" / "face_yolov8m.pt")
        person = self.model("detector", self.det_dir / "segm" / "person_yolov8m-seg.pt")
        cells, labels = [], []
        frame = self.source[0]
        found = {}
        for tag, ref, thr in (("bbox face 0.5", face, 0.5), ("bbox face 0.9", face, 0.9), ("bbox face 0.05", face, 0.05), ("segm person 0.5", person, 0.5)):
            o = self.run(self.detect, "Detect", image=self.src(), model=ref, threshold=thr, labels="", max_detections=20)
            d = o["detections"]
            found[tag] = o
            print(f"  {tag}: {len(d)} instance(s), scores {[round(float(s), 2) for s in d.scores]}, union mask area {int(o['mask'].tensor.sum())}")
            cells.append(overlay(frame, d.instance_masks(), d.boxes, [f"{n} {s:.2f}" for n, s in zip(d.names, d.scores)]))
            labels.append(tag)
        self.keep(grid(cells, labels, columns=2), "detect.png")
        d = found["bbox face 0.5"]["detections"]
        limited = self.run(self.detect, "Detect", image=self.src(), model=face, threshold=0.05, labels="", max_detections=2)["detections"]
        print(f"  max_detections=2 at threshold 0.05 -> {len(limited)} (kept scores {[round(float(s), 2) for s in limited.scores]})")
        kept = self.run(self.detect, "Detect", image=self.src(), model=face, threshold=0.5, labels="face", max_detections=20)["detections"]
        print(f"  labels='face' -> {len(kept)} instance(s)")
        try:
            self.run(self.detect, "Detect", image=self.src(), model=face, threshold=0.5, labels="cat", max_detections=20)
        except Exception as exc:  # noqa: BLE001
            print(f"  labels='cat' refused: {SinkHost.why(exc)}")
        try:
            self.run(self.detect, "Detect", image=(g.ImageValue(self.source.repeat(2, 1, 1, 1)), "Image"), model=face, threshold=0.5, labels="", max_detections=20)
        except Exception as exc:  # noqa: BLE001
            print(f"  batch of 2 refused: {SinkHost.why(exc)}")
        self.faces = d
        return found

    def sam_section(self) -> None:
        print("== SamSegment")
        sam = self.model("sam", self.sam_file)
        frame = self.source[0]
        r = self.run(self.detect, "SamSegment", image=self.src(), sam=sam, detections=(self.faces, f"Opaque<{g.opaque_registry.kind_of(self.faces)}>"), mask_threshold=0.0)
        refined = r["detections"]
        print(f"  {len(refined)} mask(s); box area vs SAM area (pixels): " + ", ".join(
            f"{int(b.sum())} -> {int(s.sum())}" for b, s in zip(self.faces.instance_masks(), refined.instance_masks())))
        for thr in (-2.0, 2.0):
            r2 = self.run(self.detect, "SamSegment", image=self.src(), sam=sam, detections=(self.faces, f"Opaque<{g.opaque_registry.kind_of(self.faces)}>"), mask_threshold=thr)
            print(f"  mask_threshold {thr}: union area {int(r2['mask'].tensor.sum())} (0.0: {int(r['mask'].tensor.sum())})")
        pas = self.run(self.detect, "SamSegment", image=self.src(), detections=(self.faces, "Opaque<graft.detect.detections>"), mask_threshold=0.0)
        print(f"  no SAM file: passthrough, {len(pas['detections'])} detection(s) unchanged: {pas['detections'] is self.faces}")
        cells = [overlay(frame, self.faces.instance_masks(), self.faces.boxes), overlay(frame, refined.instance_masks(), refined.boxes)]
        self.keep(grid(cells, ["boxes (no SAM)", "SAM refined"], columns=2), "sam.png")
        self.refined = refined

    def run_all(self) -> None:
        self.make_source()
        self.detect_section()
        self.sam_section()
        sections = {"split": self.split_section, "masks": self.masks_section, "crop": self.crop_section, "bundle": self.bundle_section,
                    "safety": self.safety_section, "detailer": self.detailer_section}
        for name, section in sections.items():
            if name not in self.a.skip:
                section()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--detectors", required=True)
    ap.add_argument("--sam", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip", default="", help="comma separated sections to skip: split, masks, crop, bundle, safety, detailer")
    Gate(ap.parse_args()).run_all()


if __name__ == "__main__":
    main()
