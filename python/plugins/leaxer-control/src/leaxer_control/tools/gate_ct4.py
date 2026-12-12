"""CT4 gate: FLUX.1 ControlNets (XLabs and diffusers layouts) in the FLUX sampler path, through the worker's executor
(in-process node host, as the CT3 gate). Run under the GPU lock from the plugin folder:

    python -m leaxer_control.tools.gate_ct4 --dev <flux1-dev-fp8.safetensors> --gguf <flux1-dev-Q8_0.gguf> \
        --clip-l <clip_l.safetensors> --t5 <t5xxl-fp8.safetensors> --ae <ae.safetensors> \
        --xlabs-canny <controlnet-flux-xlabs-canny.safetensors> --xlabs-depth <controlnet-flux-xlabs-depth.safetensors> \
        --union <controlnet-flux-union/diffusion_pytorch_model.safetensors> --depth-model <depth-anything-v2/model.safetensors> \
        --pose-det <dwpose-detector.onnx> --pose-model <dwpose-pose.onnx> --photo <photo.jpg> --out <dir> [--only base,xlabs,...]

Every step is a real node: LoadDiffusionModel, LoadFluxTextEncoders, TextEncodeFlux, LoadVAE, LoadImage, Canny, DepthMap,
OpenPose, ApplyControlNet, EmptyLatent, Sampler, VAEDecode. Until lane nodes lands the sampler hook, `seam_shim` stands
in for it (printed at the start).
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from leaxer_control.tools.gate_ct3_support import Hosts, img, labelled_sheet, short
from leaxer_control.tools.gate_ct4_support import CallTimer, others_vram_gib, ram, reset_peak, synthetic_union
from leaxer_core.image.gate_host import SinkHost
from leaxer_core.image.tensors import to_pil
from leaxer_core.loading.memory import release_pinned_memory

SEED = 20261212
PROMPT = ("street photograph of two young men walking on a sunny sidewalk in front of a blue electric city bus, an old yellow "
          "apartment building with iron balconies behind, a pedestrian on the right, bright sunlight and hard shadows, 35mm photo")
SECTIONS = ["base", "xlabs", "union", "stack", "fp8", "embedder", "modes", "leak", "gguf"]
COND = "Conditioning<flux1>"


class Gate:
    def __init__(self, a: argparse.Namespace):
        self.a, self.out = a, Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        torch.cuda.init()
        self.h = Hosts(self.out)
        self.c, self.p, self.say = self.h.core, self.h.control, self.h.say
        self.timer = CallTimer()
        self.say(f"sampler hook: {'gate stand-in (seam_shim; lane nodes has not landed the hook)' if self.h.shim else 'leaxer_core.sampling.extensions'}")
        self.say(f"VRAM used by other processes at start: {others_vram_gib():.2f} GiB; steps {a.steps}, {a.size}x{a.size}, seed {SEED}")
        self.results: dict[str, torch.Tensor] = {}
        self.latents: dict[str, str] = {}
        self.sheet: list = []

    # -- building blocks --

    def node(self, host, name, quiet=False, **kw):
        return self.h.run(host, name, quiet=quiet, **kw)

    def load(self, path: str):
        return self.node(self.c, "LoadDiffusionModel", file=SinkHost.model_file(Path(path), "diffusion_model")).outputs["model"]

    def cn(self, path: str):
        return SinkHost.model_file(Path(path), "controlnet")

    def control(self, pos, which: str, image, **kw):
        path = {"canny": self.a.xlabs_canny, "depth": self.a.xlabs_depth, "union": self.a.union}.get(which, which)
        if which == "union" or kw.pop("with_vae", False):
            kw["vae"] = (self.vae, "Vae<flux1>")
        return self.node(self.p, "ApplyControlNet", positive=(pos, COND), control_net=self.cn(path), image=img(image), **kw).outputs["positive"]

    def sample(self, pos, name: str, label: str, model=None):
        model = model or self.dev
        r = self.node(self.c, "Sampler", model=(model, f"Model<{model.arch}>"), positive=(pos, COND), latent=(self.latent, "Latent<flux1>"),
                      seed=SEED, steps=self.a.steps, cfg=1.0, sampler="euler", scheduler="simple", denoise=1.0)
        calls, ms = self.timer.take()
        lat = r.outputs["latent"]
        self.latents[name] = short(lat.samples)
        self.say(f"  -> {label}: latent {self.latents[name]}, {r.ms} ms, {calls} network calls, median {ms:.0f} ms per call, "
                 f"peak VRAM {r.peak:.2f} GiB")
        image = self.node(self.c, "VAEDecode", quiet=True, vae=(self.vae, "Vae<flux1>"), latent=(lat, "Latent<flux1>")).outputs["image"].tensor
        self.results[name] = image
        self.sheet.append((self.h.save(image, f"{name}.png"), label))
        return r, ms

    def pil(self, name: str):
        return to_pil(self.results[name][0])

    def same(self, name: str, ref: str = "render-plain") -> str:
        return "IDENTICAL" if self.latents.get(name) == self.latents.get(ref) else "DIFFERENT"

    def diff(self, a: str, b: str) -> str:
        d = (self.results[a] - self.results[b]).abs()
        return f"mean abs diff {float(d.mean()) * 255:.2f}/255"

    def forget(self, *handles) -> None:
        for h in handles:
            self.c.models.unload(h.key)
        gc.collect()
        torch.cuda.empty_cache()
        release_pinned_memory()

    # -- sections --

    def base(self) -> None:
        self.say("== base: FLUX dev (fp8 file), text encoders, VAE, control maps from the preprocessor nodes, plain render")
        self.dev = self.load(self.a.dev)
        clip = self.node(self.c, "LoadFluxTextEncoders", clip_l=SinkHost.model_file(Path(self.a.clip_l), "text_encoder"),
                         t5=SinkHost.model_file(Path(self.a.t5), "text_encoder")).outputs["clip"]
        self.vae = self.node(self.c, "LoadVAE", vae=SinkHost.model_file(Path(self.a.ae), "vae")).outputs["vae"]
        self.pos = self.node(self.c, "TextEncodeFlux", clip=(clip, "Clip<flux1>"), clip_text=PROMPT, guidance=3.5,
                             max_length="512").outputs["conditioning"]
        self.forget(clip)  # the encoders are not needed again: their RAM and VRAM go back now
        photo = self.node(self.c, "LoadImage", file=SinkHost.file(Path(self.a.photo), "image/jpeg")).outputs["image"]
        ann = lambda p: SinkHost.model_file(Path(p), "annotator")  # noqa: E731
        self.maps = {
            "canny": self.node(self.p, "Canny", image=(photo, "Image"), low=100, high=200, resolution=1024).outputs["map"].tensor,
            "depth": self.node(self.p, "DepthMap", image=(photo, "Image"), model=ann(self.a.depth_model), resolution=1024).outputs["map"].tensor,
            "pose": self.node(self.p, "OpenPose", image=(photo, "Image"), detector=ann(self.a.pose_det), pose=ann(self.a.pose_model),
                              body=True, hands=True, face=True, resolution=1024, device="cpu").outputs["map"].tensor,
        }
        for name, t in (("input-photo", photo.tensor), *((f"map-{k}", v) for k, v in self.maps.items())):
            self.sheet.append((self.h.save(t, f"{name}.png"), name))
        self.latent = self.node(self.c, "EmptyLatent", quiet=True, arch="flux1", preset="custom", width=self.a.size,
                                height=self.a.size).outputs["latent"]
        self.sample(self.pos, "render-plain", "plain, no control")
        self.h.keep_log("gate_ct4.log")

    def xlabs(self) -> None:
        for which in ("canny", "depth"):
            self.say(f"== XLabs {which}: strength 0 / 0.6 / 1 over the whole schedule, and 1 on the window 0-0.5")
            cells = [(self.pil("render-plain"), "plain")]
            for s in (0.0, 0.6, 1.0):
                name = f"render-xlabs-{which}-{s:g}"
                self.sample(self.control(self.pos, which, self.maps[which], strength=s), name, f"XLabs {which} {s:g}, 0-1")
                cells.append((self.sheet[-1][0], f"{which} {s:g}"))
            self.say(f"  strength 0 vs no control: latent {self.latents[f'render-xlabs-{which}-0']} vs {self.latents['render-plain']} "
                     f"-> {self.same(f'render-xlabs-{which}-0')}")
            name = f"render-xlabs-{which}-1-window-0-0.5"
            self.sample(self.control(self.pos, which, self.maps[which], strength=1.0, end_percent=0.5), name, f"XLabs {which} 1, 0-0.5")
            cells.append((self.sheet[-1][0], f"{which} 1, window 0-0.5"))
            labelled_sheet(cells, columns=5, cell=512).save(self.out / f"xlabs-{which}-sweep.png")
        self.h.keep_log("gate_ct4.log")

    def union(self) -> None:
        self.say("== diffusers-layout union ControlNet (no mode embedder): canny, depth and pose maps, 0.7 on 0-0.8")
        why = self.h.refused(self.p, "ApplyControlNet", positive=(self.pos, COND), control_net=self.cn(self.a.union), image=img(self.maps["canny"]))
        self.say(f"  without the vae input -> refused: {why}")
        r = self.node(self.p, "ApplyControlNet", positive=(self.pos, COND), control_net=self.cn(self.a.union), image=img(self.maps["canny"]),
                      vae=(self.vae, "Vae<flux1>"), control_type="depth")
        self.say(f"  control_type depth on a union model without a mode embedder -> stored type: "
                 f"{r.outputs['positive'].entries[0].extras['control'][0]['control_type']}")
        cells = []
        for which in ("canny", "depth", "pose"):
            name = f"render-union-{which}"
            self.sample(self.control(self.pos, "union", self.maps[which], strength=0.7, end_percent=0.8), name, f"union {which} 0.7, 0-0.8")
            cells += [(to_pil(self.maps[which][0]), f"{which} map"), (self.sheet[-1][0], f"union, {which} map")]
        labelled_sheet(cells, columns=2, cell=512).save(self.out / "union-maps.png")
        self.h.keep_log("gate_ct4.log")

    def stack(self) -> None:
        self.say("== stacked: XLabs canny 0.6 then union depth 0.6 (chained ApplyControlNet; residuals summed per block)")
        p = self.control(self.control(self.pos, "canny", self.maps["canny"], strength=0.6), "union", self.maps["depth"], strength=0.6)
        self.say(f"  entries carry {[(c['family'], c['strength']) for c in p.entries[0].extras['control']]}")
        self.stacked = p
        self.sample(p, "render-stack-canny-depth", "XLabs canny 0.6 + union depth 0.6")
        self.h.keep_log("gate_ct4.log")

    def fp8(self) -> None:
        self.say("== ControlNet dtype fp8_e4m3fn (linears stored in fp8, cast to bf16 per call) vs bf16, XLabs canny 1")
        self.sample(self.control(self.pos, "canny", self.maps["canny"], strength=1.0, dtype="fp8_e4m3fn"), "render-xlabs-canny-1-fp8",
                    "XLabs canny 1, fp8 ControlNet")
        if "render-xlabs-canny-1" in self.results:
            self.say(f"  fp8 vs bf16 ControlNet: {self.diff('render-xlabs-canny-1-fp8', 'render-xlabs-canny-1')}")
        self.h.keep_log("gate_ct4.log")

    def embedder(self) -> None:
        self.say("== union with a mode embedder (synthetic file: one double + one single block, zero residual layers)")
        path = synthetic_union(Path(self.a.scratch) / "synthetic-flux-union-modes.safetensors")
        for t in ("auto", "segment"):
            self.say(f"  control_type {t} -> refused: {self.h.refused(self.p, 'ApplyControlNet', positive=(self.pos, COND), control_net=self.cn(str(path)), image=img(self.maps['depth']), vae=(self.vae, 'Vae<flux1>'), control_type=t)}")
        p = self.control(self.pos, str(path), self.maps["depth"], strength=1.0, control_type="depth", with_vae=True)
        self.say(f"  control_type depth -> stored mode {p.entries[0].extras['control'][0]['control_type']}")
        self.sample(p, "render-union-modes-synthetic", "synthetic union with modes (zero residuals)")
        self.say(f"  zero residuals through 19 double + 38 single blocks: {self.same('render-union-modes-synthetic')} to the plain render")
        self.sheet.pop()
        self.h.keep_log("gate_ct4.log")

    def modes(self) -> None:
        self.say("== memory modes: the stacked controls (XLabs canny + union depth) per mode, every model on the CPU first")
        p = getattr(self, "stacked", None) or self.control(self.control(self.pos, "canny", self.maps["canny"], strength=0.6), "union",
                                                         self.maps["depth"], strength=0.6)
        rows = []
        for mode in ("gpu", "model_offload", "sequential_offload"):
            self.h.set_mode(mode)
            release_pinned_memory()
            reset_peak()
            r, ms = self.sample(p, f"render-mode-{mode}", f"stacked, {mode}")
            m = ram()
            rows.append((mode, r.peak, ms, r.ms, m))
            self.say(f"  {mode}: peak VRAM {r.peak:.2f} GiB, median {ms:.0f} ms per step, sampler {r.ms / 1000:.1f} s, host RSS {m['rss']:.1f} GiB "
                     f"(peak {m['peak']:.1f}), pinned {m['pinned']:.1f} GiB, latent {self.latents[f'render-mode-{mode}']}")
        self.h.set_mode("auto")
        release_pinned_memory()
        self.say("  | mode | peak VRAM GiB | median ms/step | sampler s | host peak RSS GiB |")
        for mode, peak, ms, total, m in rows:
            self.say(f"  | {mode} | {peak:.2f} | {ms:.0f} | {total / 1000:.1f} | {m['peak']:.1f} |")
        same = len({self.latents[f'render-mode-{m}'] for m, *_ in rows}) == 1
        self.say(f"  latents across modes: {'IDENTICAL' if same else 'DIFFERENT'}")
        self.h.keep_log("gate_ct4.log")

    def leak(self) -> None:
        self.say("== leak check: a plain render after every controlled one")
        base = self.latents["render-plain"]
        self.sample(self.pos, "render-plain-after", "plain after all controls")
        self.say(f"  plain after: {self.latents['render-plain-after']} vs baseline {base} -> {self.same('render-plain-after')}")
        self.sheet.pop()
        self.h.keep_log("gate_ct4.log")

    def gguf(self) -> None:
        self.say("== GGUF Q8_0 base instead of the fp8 file: plain, XLabs canny 1, union depth 0.7")
        self.forget(self.dev)
        self.say(f"  host RAM after unloading the fp8 transformer: RSS {ram()['rss']:.1f} GiB")
        model = self.load(self.a.gguf)
        cells = []
        for name, pos, label in (("render-plain", self.pos, "plain"),
                                 ("render-xlabs-canny-1", self.control(self.pos, "canny", self.maps["canny"], strength=1.0), "XLabs canny 1"),
                                 ("render-union-depth", self.control(self.pos, "union", self.maps["depth"], strength=0.7, end_percent=0.8),
                                  "union depth 0.7")):
            self.sample(pos, f"gguf-{name}", f"Q8_0 base, {label}", model=model)
            if name in self.results:
                self.say(f"  Q8_0 vs fp8 base ({label}): {self.diff(f'gguf-{name}', name)}")
                cells += [(self.pil(name), f"fp8 base, {label}"), (self.sheet[-1][0], f"Q8_0 base, {label}")]
        labelled_sheet(cells, columns=2, cell=512).save(self.out / "fp8-vs-gguf.png")
        self.forget(model)
        self.h.keep_log("gate_ct4.log")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("dev", "gguf", "clip-l", "t5", "ae", "xlabs-canny", "xlabs-depth", "union", "depth-model", "pose-det", "pose-model", "photo", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--scratch", default=None, help="where the synthetic union file is written (default: <out>/scratch)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--only", default=",".join(SECTIONS))
    a = ap.parse_args()
    a.scratch = a.scratch or str(Path(a.out) / "scratch")
    gate = Gate(a)
    wanted = [s for s in SECTIONS if s in a.only.split(",")]
    if "base" not in wanted:
        wanted.insert(0, "base")
    for section in wanted:
        getattr(gate, section)()
    labelled_sheet(gate.sheet, columns=6, cell=384).save(gate.out / "contact-sheet.png")
    gate.say("done")
    gate.h.keep_log("gate_ct4.log")


if __name__ == "__main__":
    main()
