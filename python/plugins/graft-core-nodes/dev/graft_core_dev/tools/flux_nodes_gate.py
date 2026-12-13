"""N6 gate: the FLUX nodes on real models through the worker's executor (in-process host, see `node_harness`).

    python -m graft_core_dev.tools.flux_nodes_gate --flux-dir <models dir> --out <evidence dir> \
        [--only dev,schnell,img2img,inpaint,nf4,memory] [--lora <flux lora>]

Sections: dev (LoadDiffusionModel fp8, LoadFluxTextEncoders, TextEncodeFlux at the resolved T5 length, FluxGuidance,
EmptyLatent, Sampler, VAEDecode), schnell (4 steps, T5 256), img2img (VAEEncode, Sampler denoise < 1), inpaint
(SetLatentNoiseMask), nf4 (quantize nf4 next to fp8: resident VRAM, render, optional LoRA), memory (peak VRAM per
memory mode under emulated 8 / 12 / 16 GiB cards). Run it under the GPU lock.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import graft as g
import numpy as np
import torch
from PIL import Image, ImageDraw

from graft_core_dev.tools.flux_memory import memory_section
from graft_core_dev.tools.flux_rig import SEED, Files, Rig, free_cuda, gib
from graft_core_dev.tools.nodes_gate import captioned, model_file
from graft_core_dev.tools.parity.images import image_diff, rms, tensor_hash

FOX = "a red fox sitting in fresh snow at dawn, soft golden light, detailed fur, photograph"
SIGN = 'a neon sign that says "GRAFT" on a wet brick wall at night, reflections, cinematic'
STEPS = 20


def find_files(root: Path) -> Files:
    return Files(clip_l=root / "clip_l.safetensors", t5=root / "t5xxl_fp16.safetensors", t5_fp8=root / "t5xxl_fp8_e4m3fn.safetensors",
                 ae=root / "split_files/vae/ae.safetensors", dev=root / "flux1-dev-fp8-e4m3fn.safetensors",
                 schnell=root / "flux1-schnell-fp8-e4m3fn.safetensors", gguf=root / "flux1-dev-Q4_K_S.gguf")


class Gate:
    def __init__(self, args: argparse.Namespace):
        self.files, self.out, self.args = find_files(Path(args.flux_dir)), Path(args.out), args
        self.out.mkdir(parents=True, exist_ok=True)
        self.rig = Rig()
        self.ae = self.rig.load_ae(self.files)

    def save(self, image: Image.Image, name: str) -> None:
        image.save(self.out / name)
        print(f"  wrote {name}")

    def render(self, model, clip, prompt: str, width: int, height: int, *, steps: int, guidance: float = 3.5, cfg: float = 1.0):
        enc = self.rig.encode(clip, model, prompt, guidance=guidance)
        print(f"    encode: {' | '.join(l for l in enc.logs if 'T5 length' in l)}")
        run = self.rig.sample(model, enc.outputs["conditioning"], self.rig.empty(width, height), steps=steps, cfg=cfg)
        latent = run.outputs["latent"]
        return latent, self.rig.decode(self.ae, latent), enc.outputs["conditioning"]

    # -- sections -----------------------------------------------------------------------------
    def dev(self) -> None:
        print("== dev: LoadDiffusionModel fp8, LoadFluxTextEncoders fp16 T5, euler / simple, 20 steps, guidance 3.5")
        model = self.rig.load_model(self.files.dev)
        clip = self.rig.load_encoders(self.files)
        print(f"  arch {model.arch}; sampling block {model.descriptor['sampling']}; T5 length resolved from the manifest: {self.rig.resolved_length(model)}")
        images, labels = [], []
        for name, (prompt, w, h) in {"fox": (FOX, 1024, 1024), "sign": (SIGN, 1216, 832)}.items():
            latent, image, _ = self.render(model, clip, prompt, w, h, steps=STEPS)
            print(f"  {name} {w}x{h}: latent {tensor_hash(latent.samples)}")
            self.save(image, f"dev-{name}.png")
            images.append(image)
            labels.append(f"dev fp8, {name} {w}x{h}, guidance 3.5, T5 512")
        # FluxGuidance: the same prompt at guidance 1.5 / 3.5 / 7 through the node.
        enc = self.rig.encode(clip, model, FOX)
        sweep = []
        for guid in (1.5, 3.5, 7.0):
            cond = self.rig.host.run("FluxGuidance", {"conditioning": (enc.outputs["conditioning"], "Conditioning<flux1>"), "guidance": guid}).outputs["conditioning"]
            assert cond.entries[0].extras["guidance"] == guid
            latent = self.rig.sample(model, cond, self.rig.empty(1024, 1024), steps=STEPS).outputs["latent"]
            sweep.append(self.rig.decode(self.ae, latent))
        captioned([*images[:1], *sweep], ["TextEncodeFlux guidance 3.5", "FluxGuidance 1.5", "FluxGuidance 3.5 (same pixels as the first)", "FluxGuidance 7"], 4).save(self.out / "dev-guidance.png")
        print(f"  FluxGuidance 3.5 image equals the TextEncodeFlux 3.5 image: {np.array_equal(np.asarray(sweep[1]), np.asarray(images[0]))}")
        captioned(images, labels, 2).save(self.out / "dev-grid.png")
        self.rig.forget(model, clip)

    def schnell(self) -> None:
        print("== schnell: 4 steps, no guidance, T5 256")
        model = self.rig.load_model(self.files.schnell)
        clip = self.rig.load_encoders(self.files, fp8=True)
        print(f"  arch {model.arch}; sampling block {model.descriptor['sampling']}; T5 length resolved from the manifest: {self.rig.resolved_length(model)}")
        images, labels = [], []
        for name, (prompt, w, h) in {"fox": (FOX, 1024, 1024), "sign": (SIGN, 1216, 832)}.items():
            latent, image, _ = self.render(model, clip, prompt, w, h, steps=4)
            print(f"  {name} {w}x{h}: latent {tensor_hash(latent.samples)}")
            self.save(image, f"schnell-{name}.png")
            images.append(image)
            labels.append(f"schnell fp8, {name} {w}x{h}, 4 steps, T5 256")
        captioned(images, labels, 2).save(self.out / "schnell-grid.png")
        self.rig.forget(model, clip)

    def img2img(self) -> None:
        print("== img2img: dev fox -> VAEEncode -> Sampler denoise 0.4 / 0.6 / 0.8 with a changed prompt")
        model = self.rig.load_model(self.files.dev)
        clip = self.rig.load_encoders(self.files, fp8=True)
        _, source, _ = self.render(model, clip, FOX, 1024, 1024, steps=STEPS)
        latent = self.rig.vae_encode(self.ae, source)
        print(f"  encoded to {tuple(latent.samples.shape)} {latent.arch}")
        autumn = "a red fox sitting in an autumn forest, fallen orange leaves, soft golden light, detailed fur, photograph"
        cond = self.rig.encode(clip, model, autumn).outputs["conditioning"]
        images = [source]
        for d in (0.4, 0.6, 0.8):
            out = self.rig.sample(model, cond, latent, steps=STEPS, denoise=d).outputs["latent"]
            images.append(self.rig.decode(self.ae, out))
            mad, psnr = image_diff(images[-1], source)
            print(f"  denoise {d}: mean abs pixel difference to the source {mad:.1f} / 255, PSNR {psnr:.1f} dB")
        captioned(images, ["source (txt2img)", "denoise 0.4", "denoise 0.6", "denoise 0.8"], 4).save(self.out / "img2img.png")
        self.save(source, "img2img-source.png")
        self.rig.forget(model, clip)

    def inpaint(self) -> None:
        print("== inpaint: SetLatentNoiseMask over the fox's face, prompt adds sunglasses")
        model = self.rig.load_model(self.files.dev)
        clip = self.rig.load_encoders(self.files, fp8=True)
        _, source, _ = self.render(model, clip, FOX, 1024, 1024, steps=STEPS)
        latent = self.rig.vae_encode(self.ae, source)
        mask_img = Image.new("L", (1024, 1024), 0)
        ImageDraw.Draw(mask_img).ellipse((330, 190, 680, 470), fill=255)
        mask = torch.from_numpy(np.asarray(mask_img, dtype=np.float32) / 255.0)[None]
        masked = self.rig.host.run("SetLatentNoiseMask", {"latent": (latent, "Latent<flux1>"), "mask": (g.MaskValue(tensor=mask), "Mask")}).outputs["latent"]
        cond = self.rig.encode(clip, model, "a red fox wearing round black sunglasses sitting in fresh snow at dawn, soft golden light, photograph").outputs["conditioning"]
        out = self.rig.sample(model, cond, masked, steps=STEPS).outputs["latent"]
        result = self.rig.decode(self.ae, out)
        keep = self.rig.decode(self.ae, latent)  # the VAE round trip of the source: the floor of the difference outside the mask
        outside = np.asarray(mask_img) == 0
        diff = lambda a, b, sel: float(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))[sel].mean())
        print(f"  mean abs pixel difference outside the mask: inpaint vs VAE round trip of the source {diff(result, keep, outside):.2f} / 255; "
              f"inside the mask {diff(result, keep, ~outside):.2f} / 255")
        frame = np.asarray(source).copy()
        frame[np.asarray(mask_img) > 0] = (frame[np.asarray(mask_img) > 0] * 0.5 + np.array([255, 0, 0]) * 0.5).astype(np.uint8)
        captioned([source, Image.fromarray(frame), result], ["source", "mask (red)", "inpainted: sunglasses"], 3).save(self.out / "inpaint.png")
        self.save(result, "inpaint-result.png")
        self.rig.forget(model, clip)

    def nf4(self) -> None:
        print("== nf4: quantize nf4 next to fp8 (same file, same seed, 20 steps)")
        rig = self.rig
        clip = rig.load_encoders(self.files, fp8=True)
        rows, images, latents = [], [], []
        for label, kw in (("fp8_e4m3fn (file storage)", {}), ("nf4 (block linears)", {"quantize": "nf4"})):
            model = rig.load_model(self.files.dev, **kw)
            held = rig.resident_gib(model)
            nbytes = model.descriptor["bytes"] / 2**30
            enc = rig.encode(clip, model, FOX)
            run = rig.sample(model, enc.outputs["conditioning"], rig.empty(1024, 1024), steps=STEPS)
            image = rig.decode(self.ae, run.outputs["latent"])
            peak = gib(run.peak_vram_bytes or 0)
            rows.append(f"  {label:<28} resident VRAM {held:6.2f} GiB (estimate {nbytes:.2f}), sampler peak {peak:5.2f} GiB, {run.ms / 1000:.1f} s for {STEPS} steps")
            images.append(image)
            latents.append(run.outputs["latent"].samples)
            self.save(image, f"nf4-{label.split()[0].split('_')[0]}.png")
            if kw and self.args.lora:
                self.nf4_lora(model, clip)
            rig.forget(model)
        print("\n".join(rows))
        mad, psnr = image_diff(images[1], images[0])
        print(f"  nf4 vs fp8: latent RMS {rms(latents[1], latents[0]):.3f}, mean abs pixel difference {mad:.1f} / 255, PSNR {psnr:.1f} dB")
        captioned(images, [r.strip().split(" resident")[0].strip() + " " + r.split("resident VRAM")[1].split("(")[0].strip() for r in rows], 2).save(self.out / "nf4-vs-fp8.png")
        rig.forget(clip)

    def nf4_lora(self, model, clip) -> None:
        rig = self.rig
        lora = rig.host.run("LoadLoRA", {"model": (model, f"Model<{model.arch}>"), "lora": model_file(self.args.lora, "lora"), "strength_model": 1.0, "strength_clip": 0.0})
        patched = lora.outputs["model"]
        enc = rig.encode(clip, patched, FOX)
        out = rig.sample(patched, enc.outputs["conditioning"], rig.empty(1024, 1024), steps=STEPS).outputs["latent"]
        image = rig.decode(self.ae, out)
        self.save(image, "nf4-lora.png")
        print(f"  NF4 + LoRA (side path): {' | '.join(l for l in lora.logs if 'lora' in l.lower())[:300]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--flux-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="dev,schnell,img2img,inpaint,nf4,memory")
    ap.add_argument("--lora")
    args = ap.parse_args(argv)
    gate = Gate(args)
    print(f"torch {torch.__version__}, seed {SEED}, free VRAM {gib(torch.cuda.mem_get_info()[0]):.1f} GiB")
    for name in args.only.split(","):
        if name == "memory":
            memory_section(gate.rig, gate.files, gate.ae, gate.out)
        else:
            getattr(gate, name)()
        free_cuda()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
