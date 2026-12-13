"""N5 gate: LoadLoRA through the worker's executor on real models (in-process host, see `node_harness`).

    python -m graft_core_dev.tools.lora_gate sdxl --ckpt <sdxl-vpred.safetensors> --kohya <kohya with TE> \
        --locon <LoCon> --loha <LoHa> --lokr <LoKr> --loha-source <kohya the LoHa / LoKr re-express> --out <dir> \
        [--kohya-trigger <tag> --locon-trigger <tag> --loha-trigger <tag>]
    python -m graft_core_dev.tools.lora_gate flux --fp8 <dev fp8> --gguf <dev GGUF> --clip-l <clip_l> --t5 <t5 fp16> \
        --ae <ae> --kohya <kohya> --xlabs <xlabs> --diffusers <diffusers> --out <dir>

sdxl: strength sweeps 0 / 0.5 / 1 for a kohya, a LoCon and a LoHa file (LoadCheckpoint -> LoadLoRA -> TextEncodeSDXL ->
Sampler -> VAEDecode), separate model / clip strengths, a two-LoRA stack, LoHa and LoKr against the kohya file they
re-express, merge against side path, and the base after everything (bit-exact restore).
flux: the kohya sweep on an fp8 and a GGUF base (side path), the XLabs and diffusers files at the same strengths
(latent hashes), and two stacked half-strength files against one at full strength. Run it under the GPU lock.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_core_dev.tools.gate_models import FluxModels, FluxPrompts, free
from graft_core_dev.tools.gate_runner import PLUGIN_ROOT
from graft_core_dev.tools.node_harness import NodeHost
from graft_core_dev.tools.nodes_gate import captioned, model_file, pil
from graft_core_dev.tools.parity.images import rms, tensor_hash

SEED = 20261212
NEGATIVE = "lowres, bad anatomy, bad hands, text, watermark, worst quality, low quality, blurry"
SUBJECT = "1girl, solo, long hair, looking at viewer, upper body, city street, outdoors, evening, masterpiece, best quality"


class Gate:
    def __init__(self, out: str):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.host = NodeHost(PLUGIN_ROOT)
        self.images: dict[tuple[str, float], Any] = {}

    def lora(self, model, clip, path: str, sm: float, sc: float | None = None, apply: str = "auto") -> tuple[Any, Any]:
        inputs = {"model": (model, f"Model<{model.arch}>"), "lora": model_file(path, "lora"), "strength_model": sm,
                  "strength_clip": sm if sc is None else sc, "apply": apply}
        if clip is not None:
            inputs["clip"] = (clip, f"Clip<{clip.arch}>")
        r = self.host.run("LoadLoRA", inputs)
        for line in r.logs:
            print(f"    {line}")
        return r.outputs["model"], r.outputs.get("clip")

    def sample(self, model, pos, neg, latent, **kw) -> g.LatentValue:
        inputs = {"model": (model, f"Model<{model.arch}>"), "positive": (pos, f"Conditioning<{pos.arch}>"),
                  "latent": (latent, f"Latent<{latent.arch}>"), "seed": SEED, **kw}
        if neg is not None:
            inputs["negative"] = (neg, f"Conditioning<{neg.arch}>")
        r = self.host.run("Sampler", inputs)
        patches = [ln for ln in r.logs if "patches on" in ln or "graft.models" in ln]
        print(f"    Sampler {r.ms} ms; {' | '.join(patches) or 'no patch or model changes'}")
        return r.outputs["latent"]

    def save(self, image, name: str) -> None:
        image.save(self.out / name)
        print(f"  wrote {name}")


class SdxlSection(Gate):
    def __init__(self, args):
        super().__init__(args.out)
        self.args = args
        r = self.host.run("LoadCheckpoint", {"ckpt": model_file(args.ckpt, "checkpoint")})
        print(f"LoadCheckpoint: {' | '.join(r.logs)}")
        self.ck = r.outputs
        self.latent = self.host.run("EmptyLatent", {"arch": "sdxl", "preset": "custom", "width": 1024, "height": 1024}).outputs["latent"]

    def render(self, model, clip, prompt: str) -> tuple[g.LatentValue, Any]:
        enc = lambda text: self.host.run("TextEncodeSDXL", {"clip": (clip, "Clip<sdxl>"), "text": text}).outputs["conditioning"]  # noqa: E731
        lat = self.sample(model, enc(prompt), enc(NEGATIVE), self.latent, steps=24, cfg=5.0, sampler="dpmpp_2m", scheduler="karras")
        image = self.host.run("VAEDecode", {"vae": (self.ck["vae"], "Vae<sdxl>"), "latent": (lat, "Latent<sdxl>")}).outputs["image"]
        return lat, pil(image)

    def sweep(self, label: str, path: str, prompt: str) -> dict[float, g.LatentValue]:
        print(f"== {label}: strength 0 / 0.5 / 1")
        images, latents = [], {}
        for s in (0.0, 0.5, 1.0):
            model, clip = self.lora(self.ck["model"], self.ck["clip"], path, s)
            lat, image = self.render(model, clip, prompt)
            latents[s] = lat
            images.append(image)
            self.images[(label, s)] = image
            print(f"  strength {s}: latent {tensor_hash(lat.samples)}; same handle key as the base: {model.key == self.ck['model'].key}; "
                  f"patches {len(model.descriptor.get('patches') or [])}")
        self.save(captioned(images, [f"{label} {s:g}" for s in (0.0, 0.5, 1.0)], 3), f"sdxl-{label}-sweep.png")
        return latents

    def run(self) -> None:
        a = self.args
        p_kohya, p_locon, p_loha = (f"{t}, {SUBJECT}" if t else SUBJECT for t in (a.kohya_trigger, a.locon_trigger, a.loha_trigger))
        base_lat, base_img = self.render(self.ck["model"], self.ck["clip"], p_kohya)
        kohya = self.sweep("kohya", a.kohya, p_kohya)
        print(f"  strength 0 equals the unpatched base: {tensor_hash(kohya[0.0].samples) == tensor_hash(base_lat.samples)}")
        self.sweep("locon", a.locon, p_locon)
        loha = self.sweep("loha", a.loha, p_loha)
        print("== equivalence: the LoHa and LoKr re-express the kohya file exactly (up to float error)")
        cells, labels = [], []
        lats = {}
        for label, path in (("source kohya 1.0", a.loha_source), ("LoHa 1.0 (same delta)", a.loha), ("LoKr 1.0 (same delta)", a.lokr)):
            lat, image = self.render(*self.lora(self.ck["model"], self.ck["clip"], path, 1.0), p_loha)
            lats[label] = lat.samples.cpu()
            print(f"  {label}: latent RMS vs the LoHa sweep at 1.0 {rms(lats[label], loha[1.0].samples.cpu()):.5f}, "
                  f"vs the source kohya {rms(lats[label], next(iter(lats.values()))):.5f}")
            cells.append(image)
            labels.append(label)
        kohya_img = self.images[("kohya", 1.0)]
        model, clip = self.lora(self.ck["model"], self.ck["clip"], a.kohya, 1.0, apply="side_path")
        lat, image = self.render(model, clip, p_kohya)
        print(f"  kohya 1.0 side path vs merged: latent RMS {rms(lat.samples.cpu(), kohya[1.0].samples.cpu()):.5f} "
              f"(base vs merged {rms(base_lat.samples.cpu(), kohya[1.0].samples.cpu()):.5f})")
        cells.append(image)
        labels.append("other kohya 1.0, side path")
        cells.append(kohya_img)
        labels.append("other kohya 1.0, merged")
        self.save(captioned(cells, labels, 5), "sdxl-equivalence.png")
        print("== separate model / clip strengths (kohya file with text encoder adapters)")
        cells, labels = [base_img], ["base"]
        for sm, sc in ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
            lat, image = self.render(*self.lora(self.ck["model"], self.ck["clip"], a.kohya, sm, sc), p_kohya)
            print(f"  model {sm:g} clip {sc:g}: latent RMS vs base {rms(lat.samples.cpu(), base_lat.samples.cpu()):.4f}")
            cells.append(image)
            labels.append(f"model {sm:g} / clip {sc:g}")
        self.save(captioned(cells, labels, 4), "sdxl-model-clip-strengths.png")
        print("== two-LoRA stack: LoCon then kohya, both 0.8")
        prompt = ", ".join(t for t in (a.locon_trigger, a.kohya_trigger, SUBJECT) if t)
        m1, c1 = self.lora(self.ck["model"], self.ck["clip"], a.locon, 0.8)
        m2, c2 = self.lora(m1, c1, a.kohya, 0.8)
        print(f"  stacked model patches: {len(m2.descriptor['patches'])} in order, base key kept: {m2.key == self.ck['model'].key}")
        cells = [self.render(self.ck["model"], self.ck["clip"], prompt)[1], self.render(m1, c1, prompt)[1],
                 self.render(*self.lora(self.ck["model"], self.ck["clip"], a.kohya, 0.8), prompt)[1], self.render(m2, c2, prompt)[1]]
        self.save(captioned(cells, ["base", "LoCon 0.8", "kohya 0.8", "LoCon 0.8 + kohya 0.8"], 4), "sdxl-stack.png")
        lat, _ = self.render(self.ck["model"], self.ck["clip"], p_kohya)
        print(f"== base after every patch set: latent {tensor_hash(lat.samples)} vs first base {tensor_hash(base_lat.samples)} -> "
              f"{'identical' if torch.equal(lat.samples, base_lat.samples) else 'DIFFERENT'}")


class FluxSection(Gate):
    PROMPT = "a red fox sitting in a snowy pine forest at sunrise, detailed fur, soft golden light, photograph"

    def __init__(self, args):
        super().__init__(args.out)
        self.args = args
        self.prompts = FluxPrompts(Path(args.clip_l), Path(args.t5), [self.PROMPT], lengths=(512,))

    def base(self, label: str, path: str) -> None:
        a = self.args
        models = FluxModels(self.host, Path(path), Path(a.ae), label)
        cond, latent = self.prompts.cond(self.PROMPT, models.variant), models.empty(1024, 1024)
        kw = dict(steps=20, cfg=1.0, sampler="euler", scheduler="simple")
        print(f"== FLUX {label}: kohya sweep, then XLabs and diffusers at the same strengths")
        rows, hashes, lats = {}, {}, {}
        for fmt, path_ in (("kohya", a.kohya), ("xlabs", a.xlabs), ("diffusers", a.diffusers)):
            for s in ((0.0, 0.5, 1.0) if fmt == "kohya" else (0.5, 1.0)):
                model, _ = self.lora(models.handle, None, path_, s)
                lat = self.sample(model, cond, None, latent, **kw)
                hashes[(fmt, s)], lats[(fmt, s)] = tensor_hash(lat.samples), lat.samples.cpu()
                rows[(fmt, s)] = models.decode(lat.samples)
                print(f"  {fmt} {s:g}: latent {hashes[(fmt, s)]}")
        for s in (0.5, 1.0):
            same = hashes[("kohya", s)] == hashes[("xlabs", s)] == hashes[("diffusers", s)]
            print(f"  strength {s:g}: kohya / xlabs / diffusers latents {'identical' if same else 'DIFFERENT'}")
        m1, _ = self.lora(models.handle, None, a.kohya, 0.5)
        m2, _ = self.lora(m1, None, a.diffusers, 0.5)
        lat = self.sample(m2, cond, None, latent, **kw)
        print(f"  stack kohya 0.5 + diffusers 0.5: latent RMS vs one file at 1.0 {rms(lat.samples.cpu(), lats[("kohya", 1.0)]):.5f}")
        stack = models.decode(lat.samples)
        order = [("kohya", 0.0), ("kohya", 0.5), ("kohya", 1.0), ("xlabs", 0.5), ("xlabs", 1.0), ("diffusers", 0.5), ("diffusers", 1.0)]
        self.save(captioned([rows[k] for k in order] + [stack], [f"{f} {s:g}" for f, s in order] + ["kohya 0.5 + diffusers 0.5"], 4),
                  f"flux-{label}-formats.png")
        models.close()

    def run(self) -> None:
        for label, path in (("fp8", self.args.fp8), ("gguf", self.args.gguf)):
            self.base(label, path)
            free()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sdxl")
    for name in ("ckpt", "kohya", "locon", "loha", "lokr", "loha-source", "out"):
        s.add_argument(f"--{name}", required=True)
    for name in ("kohya", "locon", "loha"):
        s.add_argument(f"--{name}-trigger", default="", help="trigger tag put in front of that file's prompt")
    f = sub.add_parser("flux")
    for name in ("fp8", "gguf", "clip-l", "t5", "ae", "kohya", "xlabs", "diffusers", "out"):
        f.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    (SdxlSection if args.cmd == "sdxl" else FluxSection)(args).run()


if __name__ == "__main__":
    main()
