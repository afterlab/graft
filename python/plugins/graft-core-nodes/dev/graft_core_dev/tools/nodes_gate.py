"""N4 gate: the SDXL loader, conditioning and latent nodes on real models through the worker's executor
(in-process host, see `node_harness`).

    python -m graft_core_dev.tools.nodes_gate --eps <eps.safetensors> --vpred <vpred-ztsnr.safetensors> \
        --vae-enc <decoder-only VAE with encoder> --vae-dec <encoder-less VAE> --ae <FLUX AE> \
        --out <evidence dir> [--only weighting,clipskip,latent,vae,combine,inpaint]

Sections: weighting (plain, (x:1.4), [x], a1111 vs comfy, BREAK, chunk counts), clipskip (ClipSetLastLayer -1 vs -2 on
one seed), latent (EmptyLatent presets, LatentUpscale methods, LatentBatch), vae (encode / decode round trips, tiled
against untiled, both decoder-only kinds, the FLUX AE), combine (ConditioningCombine / Concat), inpaint
(SetLatentNoiseMask). Run it under the GPU lock.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import graft as g
import torch
from PIL import Image

from graft_worker import _protocol as p

from graft_core_dev.tools.gate_runner import PLUGIN_ROOT
from graft_core_dev.tools.node_harness import NodeHost
from graft_core_dev.tools.parity.images import image_diff, rms, tensor_hash, to_pil

SEED, STEPS = 20261212, 24
BASE = "1girl, solo, silver hair, red eyes, red kimono, cherry blossoms, temple, looking at viewer, masterpiece, best quality"
NEGATIVE = "lowres, bad anatomy, bad hands, text, watermark, worst quality, low quality, blurry"


def model_file(path: str, kind: str) -> p.ValueDesc:
    return p.ValueDesc(ty=f"ModelFile<{kind}>", repr=p.ValueReprInline(value={"path": path, "name": Path(path).name, "kind": kind}))


def pil(image: g.ImageValue, i: int = 0) -> Image.Image:
    return to_pil(image.tensor[i].permute(2, 0, 1).cpu())


class Gate:
    def __init__(self, args: argparse.Namespace):
        self.args, self.out = args, Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.host = NodeHost(PLUGIN_ROOT)

    def load(self, path: str) -> dict[str, Any]:
        r = self.host.run("LoadCheckpoint", {"ckpt": model_file(path, "checkpoint")})
        print(f"  LoadCheckpoint {Path(path).name}: {r.ms} ms; log: {' | '.join(r.logs)}")
        return r.outputs

    def encode(self, ck: dict, text: str, **kw: Any) -> g.ConditioningValue:
        return self.host.run("TextEncodeSDXL", {"clip": (ck["clip"], "Clip<sdxl>"), "text": text, **kw}).outputs["conditioning"]

    def render(self, ck: dict, pos, neg, latent, *, steps: int = STEPS, cfg: float = 5.5, denoise: float = 1.0, seed: int = SEED,
               sampler: str = "dpmpp_2m", scheduler: str = "karras") -> g.LatentValue:
        inputs = {"model": (ck["model"], "Model<sdxl>"), "positive": (pos, "Conditioning<sdxl>"), "latent": (latent, "Latent<sdxl>"),
                  "seed": seed, "steps": steps, "cfg": cfg, "sampler": sampler, "scheduler": scheduler, "denoise": denoise}
        if neg is not None:
            inputs["negative"] = (neg, "Conditioning<sdxl>")
        return self.host.run("Sampler", inputs).outputs["latent"]

    def decode(self, vae, latent) -> g.ImageValue:
        return self.host.run("VAEDecode", {"vae": (vae, f"Vae<{vae.arch}>"), "latent": (latent, f"Latent<{latent.arch}>")}).outputs["image"]

    def empty(self, **kw: Any) -> g.LatentValue:
        return self.host.run("EmptyLatent", {"arch": "sdxl", "preset": "custom", "width": 832, "height": 832, **kw}).outputs["latent"]

    def save(self, image: Image.Image, name: str) -> None:
        image.save(self.out / name)
        print(f"  wrote {name}")

    # -- sections ---------------------------------------------------------------------------------
    def weighting(self) -> None:
        print("== weighting: one seed, one latent")
        ck = self.load(self.args.eps)
        neg = self.encode(ck, NEGATIVE)
        latent = self.empty()
        variants = {
            "plain": BASE,
            "(red kimono:1.0)": BASE.replace("red kimono", "(red kimono:1.0)"),
            "(red kimono:1.5) comfy": BASE.replace("red kimono", "(red kimono:1.5)"),
            "[red kimono] comfy": BASE.replace("red kimono", "[red kimono]"),
            "((red kimono)) comfy": BASE.replace("red kimono", "((red kimono))"),
            "(red kimono:1.5) a1111": BASE.replace("red kimono", "(red kimono:1.5)"),
            "BREAK": BASE.replace(", red kimono", " BREAK red kimono").replace(", temple", " BREAK temple"),
        }
        shots, hashes = {}, {}
        for label, text in variants.items():
            a1111 = label.endswith("a1111")
            pos = self.encode(ck, text, weighting="a1111" if a1111 else "comfy")
            e = pos.entries[0]
            lat = self.render(ck, pos, neg, latent)
            shots[label] = lat
            hashes[label] = tensor_hash(lat.samples)
            print(f"  {label:26s} cross_attn {tuple(e.cross_attn.shape)}  latent {hashes[label]}")
        base = shots["plain"].samples
        print(f"  (x:1.0) equals plain: {hashes['(red kimono:1.0)'] == hashes['plain']}")
        for label, lat in shots.items():
            print(f"  RMS vs plain  {label:26s} {rms(lat.samples.cpu(), base.cpu()):.4f}")
        print(f"  comfy vs a1111 at the same weight: RMS {rms(shots['(red kimono:1.5) comfy'].samples.cpu(), shots['(red kimono:1.5) a1111'].samples.cpu()):.4f}")
        images = [pil(self.decode(ck["vae"], lat)) for lat in shots.values()]
        self.save(captioned(images, list(shots), 4), "weighting-break.png")

    def clipskip(self) -> None:
        print("== clip skip: ClipSetLastLayer -1 vs -2, same seed")
        for name, path in (("eps", self.args.eps), ("vpred-ztsnr", self.args.vpred)):
            ck = self.load(path)
            latent = self.empty()
            cells, labels = [], []
            for layer in (-2, -1, -3):
                clip = self.host.run("ClipSetLastLayer", {"clip": (ck["clip"], "Clip<sdxl>"), "last_layer": layer}).outputs["clip"]
                same_key = clip.key == ck["clip"].key
                ck2 = {**ck, "clip": clip}
                pos, neg = self.encode(ck2, BASE), self.encode(ck2, NEGATIVE)
                lat = self.render(ck2, pos, neg, latent, cfg=5.0 if name == "eps" else 4.5)
                image = pil(self.decode(ck["vae"], lat))
                cells.append(image)
                labels.append(f"last_layer {layer}")
                print(f"  {name} layer {layer}: same weights key {same_key}; cross_attn std {float(pos.entries[0].cross_attn.std()):.3f}; latent {tensor_hash(lat.samples)}")
            self.save(captioned(cells, labels, 3), f"clipskip-{name}.png")

    def latent(self) -> None:
        print("== latent nodes")
        for arch, presets in (("sdxl", ["1024x1024", "832x1216", "1216x832", "896x1152", "1344x768", "custom"]), ("flux1", ["1024x1024", "832x1216"])):
            for preset in presets:
                lat = self.host.run("EmptyLatent", {"arch": arch, "preset": preset, "width": 960, "height": 640, "batch": 2}).outputs["latent"]
                print(f"  EmptyLatent {arch} {preset}: {tuple(lat.samples.shape)} arch {lat.arch}")
        try:
            self.host.run("EmptyLatent", {"arch": "flux1", "preset": "custom", "width": 1000, "height": 1000})
        except Exception as err:
            print(f"  EmptyLatent flux1 1000x1000 refused: {str(err)[-160:]}")
        src = g.LatentValue(samples=torch.randn(1, 4, 104, 104, generator=torch.Generator().manual_seed(1)), arch="sdxl")
        for method in ("nearest", "bilinear", "bicubic", "area"):
            up = self.host.run("LatentUpscale", {"latent": (src, "Latent<sdxl>"), "method": method, "mode": "by_factor", "factor": 1.5}).outputs["latent"]
            print(f"  LatentUpscale {method} x1.5: {tuple(src.samples.shape)} -> {tuple(up.samples.shape)}")
        to = self.host.run("LatentUpscale", {"latent": (src, "Latent<sdxl>"), "method": "bicubic", "mode": "to_size", "width": 1536, "height": 1024}).outputs["latent"]
        print(f"  LatentUpscale to_size 1536x1024: {tuple(to.samples.shape)}")
        batch = self.host.run("LatentBatch", {"items": [(src, "Latent<sdxl>"), (to, "Latent<sdxl>")]}).outputs["latent"]
        print(f"  LatentBatch (104x104 + 128x192 -> first's size): {tuple(batch.samples.shape)}")

    def vae(self) -> None:
        print("== VAE nodes")
        ck = self.load(self.args.eps)
        pos, neg = self.encode(ck, BASE), self.encode(ck, NEGATIVE)
        lat = self.render(ck, pos, neg, self.empty(width=1024, height=1024))
        img = self.decode(ck["vae"], lat)
        original = pil(img)
        cells, labels = [original], ["generated 1024"]
        for tiled in (False, True):
            enc = self.host.run("VAEEncode", {"vae": (ck["vae"], "Vae<sdxl>"), "image": (img, "Image"), "tiled": tiled, "tile_size": 512})
            back = self.host.run("VAEDecode", {"vae": (ck["vae"], "Vae<sdxl>"), "latent": (enc.outputs["latent"], "Latent<sdxl>"), "tiled": tiled, "tile_size": 512, "overlap": 64})
            im = pil(back.outputs["image"])
            mad, psnr = image_diff(original, im)
            print(f"  encode+decode tiled={tiled}: latent {tuple(enc.outputs['latent'].samples.shape)}, mean abs diff {mad:.2f}/255, PSNR {psnr:.1f} dB, "
                  f"{enc.ms}+{back.ms} ms, peak VRAM {max(enc.peak_vram_bytes or 0, back.peak_vram_bytes or 0) / 2**30:.2f} GiB")
            cells.append(im)
            labels.append(f"round trip tiled={tiled}")
        a = self.host.run("VAEDecode", {"vae": (ck["vae"], "Vae<sdxl>"), "latent": (lat, "Latent<sdxl>"), "tiled": True, "tile_size": 512, "overlap": 64}).outputs["image"]
        b = self.host.run("VAEDecode", {"vae": (ck["vae"], "Vae<sdxl>"), "latent": (lat, "Latent<sdxl>")}).outputs["image"]
        mad, psnr = image_diff(pil(a), pil(b))
        print(f"  tiled vs untiled decode of the same latent: mean abs diff {mad:.2f}/255, PSNR {psnr:.1f} dB")
        for label, path in (("decoder-only with encoder", self.args.vae_enc), ("decoder-only, no encoder keys", self.args.vae_dec)):
            vae = self.host.run("LoadVAE", {"vae": model_file(path, "vae")}).outputs["vae"]
            d = vae.descriptor
            print(f"  LoadVAE {label}: arch {vae.arch}, {d['latent_channels']} channels, can_encode {d['can_encode']}")
            im = pil(self.decode(vae, lat))
            cells.append(im)
            labels.append(label)
            try:
                self.host.run("VAEEncode", {"vae": (vae, "Vae<sdxl>"), "image": (img, "Image")})
                print("    VAEEncode ran")
            except Exception as err:
                print(f"    VAEEncode refused: {str(err)[:140]}")
        self.save(captioned(cells, labels, 3), "vae-roundtrip-decoders.png")
        if self.args.ae:
            ae = self.host.run("LoadVAE", {"vae": model_file(self.args.ae, "vae")}).outputs["vae"]
            print(f"  LoadVAE FLUX AE: arch {ae.arch}, channels {ae.descriptor['latent_channels']}, can_encode {ae.descriptor['can_encode']}")
            z = self.host.run("VAEEncode", {"vae": (ae, "Vae<flux1>"), "image": (img, "Image")}).outputs["latent"]
            back = pil(self.decode(ae, z))
            print(f"  FLUX AE round trip: latent {tuple(z.samples.shape)} std {float(z.samples.std()):.3f}, PSNR {image_diff(original, back)[1]:.1f} dB")
            self.save(captioned([original, back], ["generated", "FLUX AE round trip"], 2), "vae-flux-ae.png")

    def combine(self) -> None:
        print("== combine / concat")
        ck = self.load(self.args.eps)
        neg = self.encode(ck, NEGATIVE)
        a, b = self.encode(ck, "1girl, silver hair, red kimono, cherry blossoms, masterpiece"), self.encode(ck, "1girl, silver hair, blue school uniform, city street, masterpiece")
        comb = self.host.run("ConditioningCombine", {"items": [(a, "Conditioning<sdxl>"), (b, "Conditioning<sdxl>")]}).outputs["conditioning"]
        cat = self.host.run("ConditioningConcat", {"to": (a, "Conditioning<sdxl>"), "from": (b, "Conditioning<sdxl>")}).outputs["conditioning"]
        print(f"  Combine: {len(comb.entries)} entries; Concat: cross_attn {tuple(a.entries[0].cross_attn.shape)} + {tuple(b.entries[0].cross_attn.shape)} -> {tuple(cat.entries[0].cross_attn.shape)}")
        latent = self.empty()
        shots = [self.decode(ck["vae"], self.render(ck, c, neg, latent)) for c in (a, b, comb, cat)]
        self.save(captioned([pil(s) for s in shots], ["A", "B", "Combine(A,B)", "Concat(A,B)"], 4), "combine-concat.png")

    def inpaint(self) -> None:
        print("== SetLatentNoiseMask (inpaint)")
        ck = self.load(self.args.eps)
        neg = self.encode(ck, NEGATIVE)
        lat = self.render(ck, self.encode(ck, BASE), neg, self.empty())
        img = self.decode(ck["vae"], lat)
        mask = torch.zeros(1, 832, 832)
        mask[:, :, 416:] = 1.0
        masked = self.host.run("SetLatentNoiseMask", {"latent": (lat, "Latent<sdxl>"), "mask": (g.MaskValue(mask), "Mask")}).outputs["latent"]
        print(f"  noise_mask {tuple(masked.noise_mask.shape)}, sum {float(masked.noise_mask.sum()):.0f} (right half repaints)")
        out = self.render(ck, self.encode(ck, BASE.replace("red kimono", "blue school uniform").replace("silver hair", "pink hair")), neg, masked, denoise=0.9)
        res = self.decode(ck["vae"], out)
        left = float((out.samples[..., :52].cpu() - lat.samples[..., :52].cpu()).abs().max())
        print(f"  unmasked left half max |change| in latent space: {left:.2e}")
        self.save(captioned([pil(img), pil(res)], ["original", "right half repainted"], 2), "inpaint-mask.png")


def captioned(images, labels, cols):
    """A grid where every cell carries its own caption (rows of `cols`)."""
    from PIL import ImageDraw, ImageFont

    cell = 384
    font = ImageFont.load_default(size=16)
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 24)), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for i, (im, label) in enumerate(zip(images, labels)):
        thumb = im.copy()
        thumb.thumbnail((cell, cell))
        x, y = (i % cols) * cell, (i // cols) * (cell + 24)
        draw.text((x + 6, y + 3), label, fill=(230, 230, 230), font=font)
        sheet.paste(thumb, (x, y + 24))
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("eps", "vpred", "vae-enc", "vae-dec", "ae"):
        ap.add_argument(f"--{name}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="weighting,clipskip,latent,vae,combine,inpaint")
    args = ap.parse_args()
    gate = Gate(args)
    for section in args.only.split(","):
        getattr(gate, section)()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
