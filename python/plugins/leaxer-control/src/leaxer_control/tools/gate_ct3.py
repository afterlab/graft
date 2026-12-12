"""CT3 gate: ControlNet inside the real sampler paths, through the worker's executor (run under the GPU lock).

    python -m leaxer_control.tools.gate_ct3 --ckpt <sdxl.safetensors> --canny-cn <controlnet-sdxl-canny.safetensors> \
        --union-cn <controlnet-sdxl-union.safetensors> --tile-cn <controlnet-sdxl-tile.safetensors> \
        --depth-model <depth-anything-v2/model.safetensors> --photo <photo.jpg> --faces <multi-face.png> \
        --detector <face-detector.pt> --sam <sam.pth> --out <dir> [--only base,one,stack,union,hires,fp8,tiled,face,modes,leak]

Every step is a real node on the in-process worker host: LoadCheckpoint, TextEncodeSDXL, LoadImage, Canny, DepthMap,
ApplyControlNet, EmptyLatent, Sampler, LatentUpscale, VAEDecode, TiledUpscale and the FaceDetailer file node by node.
Until lane nodes lands the sampler hook, `seam_shim` stands in for it (printed at the start). The face section
needs the detect plugin importable (its environment on PYTHONPATH).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from leaxer_control.tools.gate_ct3_support import DETECT_ROOT, GIB, HintTap, Hosts, detailer_run, img, labelled_sheet, short
from leaxer_core.image.gate_host import SinkHost
from leaxer_core.image.tensors import to_pil

SEED = 20261212
W, H = 896, 1152
PROMPT = "outdoors, city, street, bus, 2boys, walking, coat, sunglasses, building, balcony, tree, day, sunlight, scenery, masterpiece, best quality"
NEGATIVE = "lowres, worst quality, low quality, blurry, text, watermark, signature, bad anatomy"
FACE_PROMPT = "3girls, multiple girls, school uniform, serafuku, smile, looking at viewer, classroom, detailed face, masterpiece, best quality"
SECTIONS = ["base", "one", "stack", "union", "hires", "fp8", "tiled", "face", "modes", "leak"]


class Gate:
    def __init__(self, a: argparse.Namespace):
        self.a, self.out = a, Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        torch.cuda.init()
        self.h = Hosts(self.out)
        self.c, self.p = self.h.core, self.h.control
        self.say = self.h.say
        self.say(f"sampler hook: {'gate stand-in (seam_shim; lane nodes has not landed the hook)' if self.h.shim else 'leaxer_core.sampling.extensions'}")
        self.tap = HintTap()
        self.results: dict[str, torch.Tensor] = {}
        self.sheet: list = []

    # -- building blocks --

    def node(self, host, name, **kw):
        return self.h.run(host, name, **kw)

    def cn(self, which: str):
        return SinkHost.model_file(Path(getattr(self.a, f"{which}_cn")), "controlnet", f"{which} ControlNet")

    def encode(self, text: str, w: int = W, h: int = H):
        return self.node(self.c, "TextEncodeSDXL", clip=(self.ck["clip"], "Clip<sdxl>"), text=text, width=w, height=h,
                         target_width=w, target_height=h).outputs["conditioning"]

    def control(self, pos, neg, which: str, image, **kw):
        out = self.node(self.p, "ApplyControlNet", positive=(pos, "Conditioning<sdxl>"), negative=(neg, "Conditioning<sdxl>"),
                        control_net=self.cn(which), image=img(image), **kw).outputs
        return out["positive"], out["negative"]

    def sample(self, pos, neg, latent, label: str, *, denoise: float = 1.0, steps: int | None = None):
        r = self.node(self.c, "Sampler", model=(self.ck["model"], "Model<sdxl>"), positive=(pos, "Conditioning<sdxl>"),
                      negative=(neg, "Conditioning<sdxl>"), latent=(latent, "Latent<sdxl>"), seed=SEED, steps=steps or self.a.steps,
                      cfg=5.0, sampler="dpmpp_2m", scheduler="karras", denoise=denoise)
        lat = r.outputs["latent"]
        self.say(f"  -> {label}: latent {short(lat.samples)}, {r.ms} ms, peak VRAM {r.peak:.2f} GiB")
        return lat, r

    def decode(self, latent, name: str, label: str):
        image = self.node(self.c, "VAEDecode", quiet=True, vae=(self.ck["vae"], "Vae<sdxl>"), latent=(latent, "Latent<sdxl>")).outputs["image"].tensor
        self.results[name] = image
        self.sheet.append((self.h.save(image, f"{name}.png"), label))
        return image

    def empty(self, w: int = W, h: int = H):
        return self.node(self.c, "EmptyLatent", quiet=True, arch="sdxl", preset="custom", width=w, height=h).outputs["latent"]

    # -- sections --

    def base(self) -> None:
        self.say("== base: checkpoint, prompts, control maps (Canny and DepthMap nodes), plain render")
        self.ck = self.node(self.c, "LoadCheckpoint", ckpt=SinkHost.model_file(Path(self.a.ckpt), "checkpoint")).outputs
        self.pos, self.neg = self.encode(PROMPT), self.encode(NEGATIVE)
        photo = self.node(self.c, "LoadImage", file=SinkHost.file(Path(self.a.photo), "image/jpeg")).outputs["image"]
        self.photo = photo.tensor
        self.canny = self.node(self.p, "Canny", image=(photo, "Image"), low=100, high=200, resolution=1024).outputs["map"].tensor
        self.depth = self.node(self.p, "DepthMap", image=(photo, "Image"), model=SinkHost.model_file(Path(self.a.depth_model), "annotator"),
                               resolution=1024).outputs["map"].tensor
        for t, name in ((self.photo, "input-photo"), (self.canny, "map-canny"), (self.depth, "map-depth")):
            self.sheet.append((self.h.save(t, f"{name}.png"), name))
        self.latent = self.empty()
        lat, _ = self.sample(self.pos, self.neg, self.latent, "plain (baseline)")
        self.baseline = short(lat.samples)
        self.decode(lat, "render-plain", "plain, no control")

    def one(self) -> None:
        self.say("== one control: canny 0.8 on both sides")
        self.cpos, self.cneg = self.control(self.pos, self.neg, "canny", self.canny, strength=0.8)
        self.one_latent, _ = self.sample(self.cpos, self.cneg, self.latent, "canny 0.8")
        self.decode(self.one_latent, "render-canny", "canny 0.8")

    def stack(self) -> None:
        self.say("== two stacked: canny 0.6 then union typed depth 0.6 (chained ApplyControlNet)")
        p, n = self.control(self.pos, self.neg, "canny", self.canny, strength=0.6)
        p, n = self.control(p, n, "union", self.depth, strength=0.6, control_type="depth")
        self.say(f"  entries carry {len(p.entries[0].extras['control'])} controls: "
                 f"{[(r['family'], r['strength'], r['control_type']) for r in p.entries[0].extras['control']]}")
        self.stack_cond = (p, n)
        lat, _ = self.sample(p, n, self.latent, "canny 0.6 + union depth 0.6")
        self.decode(lat, "render-stack-canny-depth", "canny 0.6 + depth 0.6 (stacked)")
        dp, dn = self.control(self.pos, self.neg, "union", self.depth, strength=0.6, control_type="depth")
        lat, _ = self.sample(dp, dn, self.latent, "union depth 0.6 alone")
        self.decode(lat, "render-union-depth", "union depth 0.6 alone")

    def union(self) -> None:
        self.say("== union with control_type")
        p, n = self.control(self.pos, self.neg, "union", self.canny, strength=0.8, control_type="canny")
        lat, _ = self.sample(p, n, self.latent, "union typed canny 0.8")
        self.decode(lat, "render-union-canny", "union, control_type canny")
        why = self.h.refused(self.p, "ApplyControlNet", positive=(self.pos, "Conditioning<sdxl>"), control_net=self.cn("union"),
                             image=img(self.canny), control_type="auto")
        self.say(f"  union with control_type auto -> refused: {why}")
        r = self.node(self.p, "ApplyControlNet", positive=(self.pos, "Conditioning<sdxl>"), control_net=self.cn("canny"),
                      image=img(self.canny), control_type="depth")
        self.say(f"  single-type model with control_type depth -> type stored: {r.outputs['positive'].entries[0].extras['control'][0]['control_type']}")

    def hires(self) -> None:
        self.say("== hires fix: LatentUpscale 1.5x + second Sampler at denoise 0.5 with the same conditioning")
        plain_first = self.sample(self.pos, self.neg, self.latent, "plain first pass")[0]
        for label, (p, n), first, name in (("with control", (self.cpos, self.cneg), self.one_latent, "render-hires-canny"),
                                           ("without control", (self.pos, self.neg), plain_first, "render-hires-plain")):
            up = self.node(self.c, "LatentUpscale", latent=(first, "Latent<sdxl>"), method="bicubic", mode="by_factor", factor=1.5).outputs["latent"]
            self.say(f"  upscaled latent {tuple(up.samples.shape)}")
            lat, _ = self.sample(p, n, up, f"hires pass {label}", denoise=0.5)
            self.decode(lat, name, f"hires 1.5x {label}")

    def fp8(self) -> None:
        self.say("== dtype: canny 0.8 with fp8_e4m3fn storage (cast-on-call linears) against fp16")
        p, n = self.control(self.pos, self.neg, "canny", self.canny, strength=0.8, dtype="fp8_e4m3fn")
        lat, _ = self.sample(p, n, self.latent, "canny 0.8 fp8")
        image = self.decode(lat, "render-canny-fp8", "canny 0.8, fp8 ControlNet")
        if "render-canny" in self.results:
            d = (image - self.results["render-canny"]).abs()
            self.say(f"  fp8 vs fp16 render: mean abs diff {float(d.mean()) * 255:.2f}/255, max {float(d.max()) * 255:.0f}/255")

    def tiled(self) -> None:
        self.say("== TiledUpscale 2x of the canny render: tile ControlNet (hint = the image being upscaled) vs none")
        src = self.results["render-canny"]
        crops = []
        for label, (p, n) in (("no control", (self.pos, self.neg)), ("tile control 0.6", self.control(self.pos, self.neg, "tile", src, strength=0.6))):
            self.tap.seen.clear()
            self.tap.active = True
            r = self.node(self.c, "TiledUpscale", image=img(src), model=(self.ck["model"], "Model<sdxl>"), positive=(p, "Conditioning<sdxl>"),
                          negative=(n, "Conditioning<sdxl>"), vae=(self.ck["vae"], "Vae<sdxl>"), upscale_by=2.0, tile_width=1024,
                          tile_height=1024, tile_padding=64, mask_blur=16, seam_fix="none", seed=SEED, steps=20, cfg=5.0,
                          denoise=0.6)
            self.tap.active = False
            up = r.outputs["image"].tensor
            name = "tiled-2x-" + ("tile-control" if "tile" in label else "no-control")
            self.h.save(up, f"{name}.png")
            self.say(f"  -> {label}: {tuple(up.shape)}, {r.ms} ms, peak VRAM {r.peak:.2f} GiB; hints cut per tile: "
                     + "; ".join(f"{reg.width}x{reg.height}+{reg.x}+{reg.y}" for reg, _ in self.tap.seen))
            box = (700, 900, 1212, 1412)  # a 512 px window over the two figures at 2x
            crops.append((to_pil(up[0]).crop(box), f"{label} (2x crop)"))
            if self.tap.seen:
                reg, hint = self.tap.seen[0]
                crops.append((to_pil(hint[0].permute(1, 2, 0)), f"hint for tile {reg.width}x{reg.height}+{reg.x}+{reg.y}"))
        crops.insert(0, (to_pil(src[0]).resize((src.shape[2] * 2, src.shape[1] * 2)).crop((700, 900, 1212, 1412)), "source, plain 2x resize"))
        labelled_sheet(crops, columns=4, cell=512).save(self.out / "tiled-compare.png")

    def face(self) -> None:
        from leaxer_core.image.tensors import pil_to_tensor
        from PIL import Image

        self.say("== FaceDetailer (the shipped subgraph file, node by node) with a canny control vs without")
        detect = SinkHost(DETECT_ROOT)
        faces = pil_to_tensor(Image.open(self.a.faces).convert("RGB"))[None]
        fw, fh = faces.shape[2], faces.shape[1]
        pos, neg = self.encode(FACE_PROMPT, fw, fh), self.encode(NEGATIVE, fw, fh)
        fmap = self.node(self.p, "Canny", image=img(faces), low=100, high=200, resolution=1024).outputs["map"].tensor
        self.h.save(fmap, "face-map-canny.png")

        bound = {"image": img(faces)[0], "vae": self.ck["vae"], "model": self.ck["model"],
                 "detector": SinkHost.model_file(Path(self.a.detector), "detector"), "sam": SinkHost.model_file(Path(self.a.sam), "sam"),
                 "seed": 777, "steps": 24, "cfg": 5.5, "denoise": 0.6, "grow": 12, "feather": 24, "sampler": "dpmpp_2m",
                 "scheduler": "karras", "padding": 48, "target_side": 1024, "threshold": 0.5}
        cells = [(to_pil(faces[0]), "source")]
        cp, cn = self.control(pos, neg, "canny", fmap, strength=0.9)
        for label, (p, n), regions in (("no control", (pos, neg), True), ("canny 0.9, region per face", (cp, cn), True),
                                       ("canny 0.9, no region (whole map squeezed)", (cp, cn), False)):
            self.tap.seen.clear()
            self.tap.active = True
            run = detailer_run(self.c, detect, regions)
            out = run.run({**bound, "positive": p, "negative": n})
            self.tap.active = False
            after = out["image"].tensor
            d = (after - faces).abs().mean()
            self.say(f"  -> {label}: mean change {float(d) * 255:.2f}/255; " + "; ".join(x for x in run.log if "Sampler" in x))
            slug = label.split(",")[0].replace(" ", "-") + ("" if regions else "-no-region")
            self.h.save(after, f"face-{slug}.png")
            cells.append((to_pil(after[0]), label))
            for reg, hint in self.tap.seen:
                cells.append((to_pil(hint[0].permute(1, 2, 0)), f"hint received ({'region ' + str(reg.width) + 'x' + str(reg.height) + '+' + str(reg.x) + '+' + str(reg.y) if reg else 'whole frame'})"))
        labelled_sheet(cells, columns=4, cell=420).save(self.out / "face-compare.png")

    def modes(self) -> None:
        self.say("== memory modes with two stacked controls (every model on the CPU before each mode)")
        p, n = self.stack_cond
        hashes = {}
        for mode in ("gpu", "model_offload", "sequential_offload"):
            self.h.set_mode(mode)
            lat, r = self.sample(p, n, self.latent, f"stacked, memory mode {mode}")
            hashes[mode] = short(lat.samples)
            placed = [line for line in r.logs if "leaxer.models" in line]
            self.say(f"  {mode}: peak VRAM {r.peak:.2f} GiB, {r.ms} ms; manager: " + " | ".join(placed[-6:]))
            self.decode(lat, f"render-mode-{mode}", f"stacked, {mode}")
        self.say(f"  latents per mode: {hashes}")
        self.h.set_mode("gpu")

    def leak(self) -> None:
        self.say("== leak check: a plain render after the controlled ones")
        lat, _ = self.sample(self.pos, self.neg, self.latent, "plain again")
        self.say(f"  plain after controls {short(lat.samples)} vs baseline {self.baseline}: "
                 f"{'IDENTICAL' if short(lat.samples) == self.baseline else 'DIFFERENT'}")

    def finish(self) -> None:
        labelled_sheet(self.sheet, columns=5).save(self.out / "contact-sheet.png")
        self.say(f"max VRAM allocated in the process: {torch.cuda.max_memory_allocated() / GIB:.2f} GiB")
        self.h.keep_log()


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("ckpt", "canny_cn", "union_cn", "tile_cn", "depth_model", "photo", "faces", "detector", "sam", "out"):
        ap.add_argument("--" + name.replace("_", "-"), dest=name, required=name in ("ckpt", "canny_cn", "photo", "depth_model", "out"))
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--only", default=",".join(SECTIONS))
    a = ap.parse_args()
    g = Gate(a)
    picked = [s for s in a.only.split(",") if s]
    try:
        for s in ["base", *[x for x in SECTIONS if x != "base" and x in picked]]:
            getattr(g, s)()
    finally:
        g.finish()


if __name__ == "__main__":
    main()
