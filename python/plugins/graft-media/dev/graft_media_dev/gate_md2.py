"""MD2 gate: LoadText, PreviewMask, PreviewLatent, CompareImages and CompareVideos through the worker's own in-process node host.
Dev tooling; the nodes never import it.

    python -m graft_media_dev.gate_md2 --clip <video with audio> --out <evidence dir> --section text,video
    flock "$GRAFT_GPU_LOCK" python -m graft_media_dev.gate_md2 --clip <video> --out <dir> --section gpu \
        --ckpt <sdxl checkpoint> --ae <FLUX autoencoder>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import graft as g
from os import getenv
import numpy as np
import torch
from graft_worker import _protocol as p
from graft_worker.preview import load_matrices
from PIL import Image

from graft_core_dev.image_gate_host import SinkHost, sheet
from graft_core.toolkit.images import to_pil
from graft_core_dev.tools.gate_runner import PLUGIN_ROOT as CORE_ROOT
from graft_core_dev.tools.node_harness import NodeHost
from graft_media_dev import gate as gm

PROMPT = "1girl, solo, silver hair, red eyes, red kimono, cherry blossoms, temple, looking at viewer, masterpiece, best quality"
NEGATIVE = "lowres, bad anatomy, bad hands, text, watermark, worst quality, low quality, blurry"
TEXT = """# prompt bank for the gate
a red fox in the snow

   # indented comment
a lighthouse at dusk
  
## double hash is a comment too
a market street in the rain
"""


def model_file(path: str, kind: str) -> p.ValueDesc:
    return p.ValueDesc(ty=f"ModelFile<{kind}>", repr=p.ValueReprInline(value={"path": path, "name": Path(path).name, "kind": kind}))


class Md2:
    def __init__(self, args: argparse.Namespace):
        self.args, self.out = args, args.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.work = self.out / "files"
        self.work.mkdir(exist_ok=True)
        self.scratch = args.scratch
        self.media = None if args.section == "core" else SinkHost(gm.PLUGIN_ROOT)  # the two plugins cannot share one process: manifests collect from one registry

    def run(self, node: str, **inputs):
        r = self.media.run(node, inputs)
        print(f"  {node}: {r.ms} ms")
        return r.outputs

    def look(self, files: list, prefix: str) -> list[Path]:
        """Copy emitted files next to the evidence and print their meta."""
        out = []
        for i, f in enumerate(files):
            dst = self.out / f"{prefix}{i}{Path(f.path).suffix}"
            dst.write_bytes(Path(f.path).read_bytes())
            out.append(dst)
            print(f"    {dst.name}: {f.mime} meta {gm.META.get(str(f.path))}")
        return out

    # -- LoadText --
    def text(self) -> None:
        print("== LoadText")
        txt = self.work / "bank.txt"
        txt.write_text(TEXT, encoding="utf-8")
        u16 = self.work / "bank-utf16.txt"
        u16.write_bytes(TEXT.encode("utf-16"))
        l1 = self.work / "bank-latin1.txt"
        l1.write_bytes("caf\xe9 au lait\nna\xefve\n".encode("latin-1"))
        base = dict(file=None, text=None, skip_empty=True, comment_prefix="#", encoding="auto")
        f = lambda path: SinkHost.file(path, "text/plain")  # noqa: E731
        cases = [
            ("file with comments and blank lines (defaults)", dict(file=f(txt))),
            ("same file, skip_empty off", dict(file=f(txt), skip_empty=False)),
            ("same file, comment_prefix empty", dict(file=f(txt), comment_prefix="")),
            ("same file, comment_prefix '##'", dict(file=f(txt), comment_prefix="##")),
            ("pasted text only", dict(text="first line\n\n# note\nsecond line\n")),
            ("file + pasted text", dict(file=f(txt), text="pasted tail line")),
            ("utf-16 file, auto", dict(file=f(u16))),
            ("latin-1 file, auto", dict(file=f(l1))),
            ("latin-1 file, forced utf-8", dict(file=f(l1), encoding="utf-8")),
            ("neither file nor text", dict()),
        ]
        for label, over in cases:
            print(f"  [{label}]")
            try:
                r = self.media.run("LoadText", {**base, **over}).outputs
                print("    text :", repr(r["text"]))
                print("    lines:", r["lines"])
            except Exception as exc:  # noqa: BLE001
                print("    error:", SinkHost.why(exc))

    # -- compare videos --
    def video(self) -> None:
        print("== CompareVideos")
        base = dict(file=SinkHost.file(self.args.clip, "video/*"), start_frame=0, frame_count=48, every_nth=1, resize="none", width=0, height=0, force_fps=0.0)
        a = self.run("LoadVideo", **base)
        b = self.run("LoadVideo", **{**base, "resize": "to_width", "width": 320, "every_nth": 2})
        # B is a darker, half-rate, half-size take of the same shots
        fb = (b["frames"].tensor * 0.6).clamp(0, 1)
        r = self.run("CompareVideos", a=(a["frames"], "Image"), b=(g.ImageValue(fb), "Image"), fps=a["fps"], fps_b=b["fps"],
                     audio_a=a["audio"], audio_b=None, mode="wipe")
        files = [r["a"], r["b"]]
        for name, fv in zip("ab", files):
            dst = self.out / f"compare-videos-{name}{Path(fv.path).suffix}"
            dst.write_bytes(Path(fv.path).read_bytes())
            print(f"  {dst.name}: {gm.brief(dst)}")
            print(f"    meta: {gm.META.get(str(fv.path))}")
            (self.out / f"ffprobe-compare-{name}.json").write_text(json.dumps(gm.ffprobe_json(dst), indent=1))
        r2 = self.run("CompareVideos", a=(a["frames"], "Image"), b=(g.ImageValue(fb), "Image"), fps=24.0, fps_b=0.0, audio_a=None, audio_b=None, mode="side_by_side")
        print("  fps_b 0 uses fps:", gm.brief(Path(r2["b"].path)))
        cells = []
        for fv, label in ((files[0], "A"), (files[1], "B")):
            for t in (0.2, 1.0, 1.8):
                png = self.work / f"cv_{label}_{t}.png"
                subprocess.run([gm.ff.find("ffmpeg"), *gm.ff.BASE, "-y", "-ss", str(t), "-i", f"file:{fv.path}", "-frames:v", "1", f"file:{png}"], check=True)
                cells.append((Image.open(png).convert("RGB"), f"{label} @ {t}s"))
        sheet([c for c, _ in cells], [n for _, n in cells], columns=3, cell=320).save(self.out / "compare-videos-frames.png")
        print("  wrote compare-videos-frames.png")

    # -- GPU, core pack part (own process): SDXL renders, the FLUX autoencoder; tensors go to the scratch folder --
    def core(self) -> None:
        core = NodeHost(CORE_ROOT)
        a = self.args
        ck = core.run("LoadCheckpoint", {"ckpt": model_file(str(a.ckpt), "checkpoint")}).outputs
        pos = core.run("TextEncodeSDXL", {"clip": (ck["clip"], "Clip<sdxl>"), "text": PROMPT}).outputs["conditioning"]
        neg = core.run("TextEncodeSDXL", {"clip": (ck["clip"], "Clip<sdxl>"), "text": NEGATIVE}).outputs["conditioning"]
        empty = core.run("EmptyLatent", {"arch": "sdxl", "preset": "custom", "width": 832, "height": 832}).outputs["latent"]
        lat, img = [], []
        for seed in (20261212, 7):
            sampled = core.run("Sampler", {"model": (ck["model"], "Model<sdxl>"), "positive": (pos, "Conditioning<sdxl>"), "negative": (neg, "Conditioning<sdxl>"),
                                           "latent": (empty, "Latent<sdxl>"), "seed": seed, "steps": 20, "cfg": 5.5, "sampler": "dpmpp_2m",
                                           "scheduler": "karras", "denoise": 1.0}).outputs["latent"]
            lat.append(sampled)
            img.append(core.run("VAEDecode", {"vae": (ck["vae"], "Vae<sdxl>"), "latent": (sampled, "Latent<sdxl>")}).outputs["image"])
            print(f"  SDXL seed {seed}: latent {tuple(sampled.samples.shape)} arch {sampled.arch}")
        # FLUX: the autoencoder encodes the SDXL render into a FLUX latent (a real FLUX-space latent)
        ae = core.run("LoadVAE", {"vae": model_file(str(a.ae), "vae")}).outputs["vae"]
        flux_img = torch.nn.functional.interpolate(img[1].tensor.permute(0, 3, 1, 2), size=(832, 832), mode="bilinear").permute(0, 2, 3, 1)
        z = core.run("VAEEncode", {"vae": (ae, "Vae<flux1>"), "image": (g.ImageValue(flux_img), "Image")}).outputs["latent"]
        print(f"  FLUX latent {tuple(z.samples.shape)} arch {z.arch}")
        dec = core.run("VAEDecode", {"vae": (ae, "Vae<flux1>"), "latent": (z, "Latent<flux1>")}).outputs["image"]
        self.scratch.mkdir(parents=True, exist_ok=True)
        torch.save({"lat0": lat[0].samples.cpu(), "lat1": lat[1].samples.cpu(), "img0": img[0].tensor.cpu(), "img1": img[1].tensor.cpu(),
                    "z": z.samples.cpu(), "z_arch": z.arch, "dec": dec.tensor.cpu()}, self.scratch / "md2.pt")
        print("  saved tensors")

    # -- GPU, media part: previews of the saved latents, masks, compare images --
    def gpu(self) -> None:
        saved = torch.load(self.scratch / "md2.pt", weights_only=True)
        lat = [g.LatentValue(samples=saved["lat0"], arch="sdxl"), g.LatentValue(samples=saved["lat1"], arch="sdxl")]
        img = [g.ImageValue(saved["img0"]), g.ImageValue(saved["img1"])]
        z, dec = g.LatentValue(samples=saved["z"], arch=saved["z_arch"]), g.ImageValue(saved["dec"])
        print("== PreviewLatent")
        load_matrices(CORE_ROOT)  # the worker does this for each plugin it loads
        cells, labels = [], []
        pv_sdxl = self.run("PreviewLatent", latent=(lat[0], "Latent<sdxl>"))["files"]
        self.show_latent("sdxl", img[0].tensor[0], pv_sdxl[0], cells, labels)
        pv_flux = self.run("PreviewLatent", latent=(z, f"Latent<{z.arch}>"))["files"]
        self.show_latent("flux", dec.tensor[0], pv_flux[0], cells, labels)
        sheet(cells, labels, columns=3, cell=420).save(self.out / "preview-latent-sheet.png")
        print("  wrote preview-latent-sheet.png")
        batch = g.LatentValue(samples=torch.cat([lat[0].samples, lat[1].samples]), arch="sdxl")
        r = self.run("PreviewLatent", latent=(batch, "Latent<sdxl>"))["files"]
        print(f"  batch of 2 gives {len(r)} files, sizes {[(Image.open(f.path).size) for f in r]}")
        print("== PreviewMask")
        self.masks(img[0].tensor)
        print("== CompareImages")
        self.compare(img)

    def show_latent(self, name: str, decoded: torch.Tensor, pv: g.FileValue, cells: list, labels: list) -> None:
        pv_img = Image.open(pv.path).convert("RGB")
        dec = to_pil(decoded)
        print(f"  {name}: preview {pv_img.size} meta {gm.META.get(str(pv.path))}")
        small = np.asarray(dec.resize(pv_img.size, Image.Resampling.BOX), dtype=np.float32)
        print(f"  {name}: mean abs colour difference preview vs decode (0..255): {np.abs(small - np.asarray(pv_img, dtype=np.float32)).mean():.1f}")
        cells.extend([dec, pv_img, Image.blend(dec.resize(pv_img.size), pv_img, 0.5)])
        labels.extend([f"{name}: VAE decode", f"{name}: PreviewLatent (matrix, bilinear x8)", f"{name}: 50% blend"])
        pv_img.save(self.out / f"preview-latent-{name}.png")
        dec.save(self.out / f"vae-decode-{name}.png")

    def masks(self, image: torch.Tensor) -> None:
        h, w = image.shape[1:3]
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        ellipse = (((xx - w * 0.5) / (w * 0.28)) ** 2 + ((yy - h * 0.42) / (h * 0.34)) ** 2 < 1).float()
        luma = (image[0] * torch.tensor([0.299, 0.587, 0.114])).sum(-1)
        bright = (luma > 0.6).float()
        painted = (ellipse * 0.5 + bright * 0.5).clamp(0, 1)  # soft: a painted ellipse plus the bright areas
        mask = g.MaskValue(torch.stack([painted, ellipse]))
        files = self.run("PreviewMask", mask=(mask, "Mask"), image=None, mode="mask", color="#FF3B30AA")["files"]
        m = self.look(files, "preview-mask-")
        ov = self.look(self.run("PreviewMask", mask=(mask, "Mask"), image=(image, "Image"), mode="overlay", color="#FF3B30AA")["files"], "preview-overlay-")
        ov2 = self.look(self.run("PreviewMask", mask=(g.MaskValue(painted[None, :h // 2, :w // 2]), "Mask"), image=(image, "Image"), mode="overlay", color="#00C8FF")["files"], "preview-overlay-small-mask-")
        try:
            self.media.run("PreviewMask", {"mask": (mask, "Mask"), "image": None, "mode": "overlay", "color": "#FF3B30AA"})
        except Exception as exc:  # noqa: BLE001
            print("  overlay without an image:", SinkHost.why(exc))
        print("  mask PNG modes:", [Image.open(x).mode for x in m])
        sheet([Image.open(x).convert("RGB") for x in [*m, *ov, *ov2]], ["mask 0 (soft)", "mask 1 (ellipse)", "overlay 0", "overlay 1", "overlay, half-size mask, #00C8FF"], columns=3, cell=360).save(self.out / "preview-mask-sheet.png")
        print("  wrote preview-mask-sheet.png")

    def compare(self, img: list) -> None:
        r = self.run("CompareImages", a=(img[0], "Image"), b=(img[1], "Image"), mode="wipe")
        pa, pb = self.look(r["a"], "compare-a-"), self.look(r["b"], "compare-b-")
        r = self.run("CompareImages", a=(g.ImageValue(torch.cat([img[0].tensor, img[1].tensor])), "Image"), b=(img[1], "Image"), mode="difference")
        print(f"  batch 2 vs 1: {len(r['a'])} A files, {len(r['b'])} B files (B repeats its last image)")
        print("  roles:", [gm.META[str(f.path)]["role"] for f in r["a"] + r["b"]])
        sheet([Image.open(x).convert("RGB") for x in (pa[0], pb[0])], ["A (seed 20261212)", "B (seed 7)"], columns=2, cell=420).save(self.out / "compare-images-sheet.png")
        print("  wrote compare-images-sheet.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--section", default="text,video")
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--ae", type=Path)
    ap.add_argument("--scratch", type=Path, default=Path(getenv("GRAFT_SCRATCH_DIR", ".")) / "md2")
    args = ap.parse_args()
    gm._record_meta()
    gate = Md2(args)
    for name in args.section.split(","):
        getattr(gate, name)()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
