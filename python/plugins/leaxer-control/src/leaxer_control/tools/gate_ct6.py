"""CT6 gate: IP-Adapter for FLUX.1 (XLabs v2 layout, CLIP ViT-L/14 encoder) through the worker's executor (in-process node
host, as the CT4 / CT5 gates). Run under the GPU lock from the plugin folder:

    python -m leaxer_control.tools.gate_ct6 --dev <flux1-dev-fp8.safetensors> --gguf <flux1-dev-Q8_0.gguf> \
        --clip-l <clip_l.safetensors> --t5 <t5xxl-fp8.safetensors> --ae <ae.safetensors> \
        --ip <ipadapter-flux.safetensors> --encoder <clip-vision-vit-l/model.safetensors> \
        --vit-h <clip-vision-vit-h/model.safetensors> --canny-cn <controlnet-flux-xlabs-canny.safetensors> \
        --style <reference 1> --portrait <reference 2> --photo <photo for the canny map> --out <dir> [--only base,sweep,...]

Every step is a real node: LoadDiffusionModel, LoadFluxTextEncoders, TextEncodeFlux, LoadVAE, LoadImage, Canny, ApplyIPAdapter,
ApplyControlNet, EmptyLatent, Sampler, VAEDecode. Until lane nodes lands the sampler hook, `seam_shim` stands in for it.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import leaxer as lx
import torch

from leaxer_control.ipadapter.flux_attention import FluxIpProcessor
from leaxer_control.ipadapter.flux_regional import RegionalComposite
from leaxer_control.tools.gate_ct3_support import GIB, Hosts, img, labelled_sheet, short
from leaxer_control.tools.gate_ct4_support import CallTimer, others_vram_gib, ram, reset_peak
from leaxer_core.image.gate_host import SinkHost
from leaxer_core.image.tensors import to_pil
from leaxer_core.loading.memory import release_pinned_memory

SEED = 20261212
PROMPT = "photograph of a young woman standing in a quiet temple courtyard, upper body, looking at the camera, soft daylight, 50mm photo"
PAIR_PROMPT = ("photograph of two young women standing side by side in a quiet temple courtyard, full body, both looking at the camera, "
               "soft daylight, wide shot")
BUS_PROMPT = ("street photograph of two young men walking on a sunny sidewalk in front of a city bus, an old apartment building with "
              "iron balconies behind, a pedestrian on the right, bright sunlight and hard shadows, 35mm photo")
SECTIONS = ["base", "sweep", "types", "multi", "mask", "control", "window", "refuse", "leak", "diff", "modes", "gguf"]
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

    def file(self, which: str, kind: str):
        return SinkHost.model_file(Path(getattr(self.a, which)), kind, f"{which} {kind}")

    def encode(self, text: str):
        return self.node(self.c, "TextEncodeFlux", clip=(self.clip, "Clip<flux1>"), clip_text=text, guidance=3.5,
                         max_length="512").outputs["conditioning"]

    def adapter(self, pos, images, encoder: str = "encoder", **kw):
        return self.node(self.p, "ApplyIPAdapter", positive=(pos, COND), ipadapter=self.file("ip", "ipadapter"),
                         clip_vision=self.file(encoder, "clip_vision"), images=img(images), **kw).outputs["positive"]

    def sample(self, pos, name: str, label: str, model=None, latent=None):
        model = model or self.dev
        r = self.node(self.c, "Sampler", model=(model, f"Model<{model.arch}>"), positive=(pos, COND),
                      latent=(latent or self.latent, "Latent<flux1>"), seed=SEED, steps=self.a.steps, cfg=1.0, sampler="euler",
                      scheduler="simple", denoise=1.0)
        calls, ms = self.timer.take()
        lat = r.outputs["latent"]
        self.latents[name] = short(lat.samples)
        self.say(f"  -> {label}: latent {self.latents[name]}, {r.ms} ms, {calls} network calls, median {ms:.0f} ms per call, "
                 f"peak VRAM {r.peak:.2f} GiB")
        image = self.node(self.c, "VAEDecode", quiet=True, vae=(self.vae, "Vae<flux1>"), latent=(lat, "Latent<flux1>")).outputs["image"].tensor
        self.results[name] = image
        self.sheet.append((self.h.save(image, f"{name}.png"), label))
        return r, ms

    def same(self, name: str, ref: str = "render-plain") -> str:
        return "IDENTICAL" if self.latents.get(name) == self.latents.get(ref) else "DIFFERENT"

    def mad(self, a: str, b: str) -> str:
        return f"mean abs diff {float((self.results[a] - self.results[b]).abs().mean()) * 255:.2f}/255"

    def compare(self, names: list[tuple[str, str]], file: str, columns: int = 4) -> None:
        labelled_sheet([(to_pil(self.results[n][0]), label) for n, label in names], columns=columns, cell=512).save(self.out / file)

    def load_image(self, which: str) -> torch.Tensor:
        path = Path(getattr(self.a, which))
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        t = self.node(self.c, "LoadImage", quiet=True, file=SinkHost.file(path, mime)).outputs["image"].tensor
        self.results[f"input-{which}"] = t
        self.sheet.append((self.h.save(t, f"input-{which}.png"), f"input: {which}"))
        return t

    def forget(self, *handles) -> None:
        for h in handles:
            self.c.models.unload(h.key)
        gc.collect()
        torch.cuda.empty_cache()
        release_pinned_memory()

    def keep(self) -> None:
        self.h.keep_log("gate_ct6.log")

    # -- sections --

    def base(self) -> None:
        self.say("== base: FLUX dev (fp8 file), text encoders, VAE, references, plain render")
        self.say(f"  host RAM at start: {ram()}")
        self.dev = self.node(self.c, "LoadDiffusionModel", file=self.file("dev", "diffusion_model")).outputs["model"]
        self.clip = self.node(self.c, "LoadFluxTextEncoders", clip_l=self.file("clip_l", "text_encoder"),
                              t5=self.file("t5", "text_encoder")).outputs["clip"]
        self.vae = self.node(self.c, "LoadVAE", vae=self.file("ae", "vae")).outputs["vae"]
        self.pos, self.pair, self.bus = self.encode(PROMPT), self.encode(PAIR_PROMPT), self.encode(BUS_PROMPT)
        self.forget(self.clip)  # not needed again: RAM and VRAM back now
        self.style, self.portrait, self.photo = self.load_image("style"), self.load_image("portrait"), self.load_image("photo")
        self.latent = self.node(self.c, "EmptyLatent", quiet=True, arch="flux1", preset="custom", width=self.a.size,
                                height=self.a.size).outputs["latent"]
        self.sample(self.pos, "render-plain", "plain (baseline)")
        self.keep()

    def sweep(self) -> None:
        self.say("== weight sweep: reference 1 (style), linear, weight 0 / 0.5 / 1")
        for w in (0.0, 0.5, 1.0):
            self.sample(self.adapter(self.pos, self.style, weight=w), f"render-ip-w{w:g}", f"IP-Adapter, reference 1, weight {w:g}")
        self.say(f"  weight 0 vs baseline: {self.latents['render-ip-w0']} vs {self.latents['render-plain']} -> {self.same('render-ip-w0')}")
        self.compare([("input-style", "reference 1"), ("render-plain", "plain"), ("render-ip-w0", "weight 0"), ("render-ip-w0.5", "weight 0.5"),
                      ("render-ip-w1", "weight 1")], "sweep.png", columns=5)
        self.keep()

    def types(self) -> None:
        self.say("== FLUX weight types along the 19 double blocks: reference 1, weight 1")
        for wt in ("ease_in", "ease_out", "ease_in_out", "reverse_in_out"):
            self.sample(self.adapter(self.pos, self.style, weight=1.0, weight_type=wt), f"render-type-{wt}", f"weight 1, {wt}")
        self.compare([("render-plain", "plain"), ("render-ip-w1", "linear"), ("render-type-ease_in", "ease_in"),
                      ("render-type-ease_out", "ease_out"), ("render-type-ease_in_out", "ease_in_out"),
                      ("render-type-reverse_in_out", "reverse_in_out")], "types.png", columns=3)
        self.keep()

    def multi(self) -> None:
        self.say("== two references (style + portrait), weight 1: each alone, concat, average, weighted norm_average")
        portrait = torch.nn.functional.interpolate(self.portrait.permute(0, 3, 1, 2), size=self.style.shape[1:3], mode="bilinear",
                                                   antialias=True).permute(0, 2, 3, 1)
        pair = torch.cat([self.style, portrait])
        self.sample(self.adapter(self.pos, self.portrait, weight=1.0), "render-portrait-only", "reference 2 only, weight 1")
        for mode, weights in (("concat", ""), ("average", ""), ("norm_average", "0.3, 0.7")):
            p = self.adapter(self.pos, pair, weight=1.0, combine=mode, image_weights=weights)
            self.say(f"  {mode}: tokens {tuple(p.entries[0].extras['ip_adapter.0.tokens'].shape)}")
            self.sample(p, f"render-multi-{mode}", f"references 1 + 2, {mode} {weights}".strip())
        self.compare([("input-style", "reference 1"), ("input-portrait", "reference 2"), ("render-ip-w1", "reference 1 only"),
                      ("render-portrait-only", "reference 2 only"), ("render-multi-concat", "concat"), ("render-multi-average", "average"),
                      ("render-multi-norm_average", "norm_average 0.3 / 0.7")], "multi.png", columns=4)
        self.keep()

    def half(self, side: str) -> torch.Tensor:
        size = self.a.size
        m = torch.zeros(1, size, size)
        m[:, :, : size // 2] = 1.0
        return m if side == "left" else 1.0 - m

    def halves(self, name: str, label: str) -> None:
        size = self.a.size
        d = (self.results[name] - self.results["render-pair-plain"]).abs()
        self.say(f"  {label} vs plain: mean abs diff left half {float(d[:, :, : size // 2].mean()) * 255:.2f}/255, "
                 f"right half {float(d[:, :, size // 2:].mean()) * 255:.2f}/255")

    def mask(self) -> None:
        self.say("== attention mask (regional composite): two-women prompt, reference 1 at 1 and 0.6, left half vs right half")
        self.sample(self.pair, "render-pair-plain", "two women, no adapter")
        cells = [("input-style", "reference 1"), ("render-pair-plain", "no adapter")]
        for w in (1.0, 0.6):
            self.sample(self.adapter(self.pair, self.style, weight=w), f"render-pair-full-{w:g}", f"two women, adapter {w:g} everywhere")
            cells.append((f"render-pair-full-{w:g}", f"adapter {w:g}, no mask"))
            for side in ("left", "right"):
                name = f"render-mask-{side}-{w:g}"
                self.sample(self.adapter(self.pair, self.style, weight=w, attn_mask=(lx.MaskValue(self.half(side)), "Mask")), name,
                            f"two women, adapter {w:g} masked to the {side} half")
                cells.append((name, f"adapter {w:g}, mask: {side} half"))
                self.halves(name, f"{w:g}, {side}-masked")
        self.say("  two masked adapters in one run: reference 1 on the left half, reference 2 on the right half, weight 1 each")
        both = self.adapter(self.adapter(self.pair, self.style, weight=1.0, attn_mask=(lx.MaskValue(self.half("left")), "Mask")),
                            self.portrait, weight=1.0, attn_mask=(lx.MaskValue(self.half("right")), "Mask"))
        self.sample(both, "render-mask-two", "reference 1 left + reference 2 right")
        cells += [("input-portrait", "reference 2"), ("render-mask-two", "ref 1 left + ref 2 right, 1")]
        self.halves("render-mask-two", "two masked adapters")
        self.compare(cells, "mask.png", columns=4)
        self.keep()

    def control(self) -> None:
        self.say("== IP-Adapter + FLUX ControlNet in one run: XLabs canny of the photo (0.7, 0-0.6) with reference 1 at 1")
        canny = self.node(self.p, "Canny", image=img(self.photo), low=100, high=200, resolution=1024).outputs["map"].tensor
        self.results["map-canny"] = canny
        self.h.save(canny, "map-canny.png")
        cp = self.node(self.p, "ApplyControlNet", positive=(self.bus, COND), control_net=self.file("canny_cn", "controlnet"), image=img(canny),
                       strength=0.7, end_percent=0.6).outputs["positive"]
        self.sample(self.bus, "render-bus-plain", "bus prompt, plain")
        self.sample(cp, "render-control-only", "canny 0.7 only")
        self.sample(self.adapter(self.bus, self.style, weight=1.0), "render-bus-ip", "IP-Adapter 1 only (reference 1)")
        both = self.adapter(cp, self.style, weight=1.0)
        self.say(f"  entries carry control {len(both.entries[0].extras['control'])} + ip_adapter {len(both.entries[0].extras['ip_adapter'])}")
        self.both = both
        self.sample(both, "render-control-ip", "canny 0.7 + IP-Adapter 1")
        self.compare([("map-canny", "canny map"), ("input-style", "reference 1"), ("render-bus-plain", "plain"), ("render-control-only", "ControlNet only"),
                      ("render-bus-ip", "IP-Adapter only"), ("render-control-ip", "ControlNet + IP-Adapter")], "control-ip.png", columns=3)
        self.keep()

    def window(self) -> None:
        self.say("== sigma window: reference 1, weight 1, active on 0-0.5 and on 0.5-1 of the schedule")
        for lo, hi in ((0.0, 0.5), (0.5, 1.0)):
            self.sample(self.adapter(self.pos, self.style, weight=1.0, start_percent=lo, end_percent=hi), f"render-window-{lo:g}-{hi:g}",
                        f"weight 1, window {lo:g}-{hi:g}")
        self.compare([("render-plain", "plain"), ("render-ip-w1", "window 0-1"), ("render-window-0-0.5", "window 0-0.5"),
                      ("render-window-0.5-1", "window 0.5-1")], "window.png")
        self.keep()

    def refuse(self) -> None:
        self.say("== refusals")
        if self.a.vit_h:
            why = self.h.refused(self.p, "ApplyIPAdapter", positive=(self.pos, COND), ipadapter=self.file("ip", "ipadapter"),
                                 clip_vision=self.file("vit_h", "clip_vision"), images=img(self.style))
            self.say(f"  FLUX adapter with the ViT-H encoder -> {why}")
        why = self.h.refused(self.p, "ApplyIPAdapter", positive=(self.pos, COND), ipadapter=self.file("ip", "ipadapter"),
                             clip_vision=self.file("encoder", "clip_vision"), images=img(self.style), weight_type="style_transfer")
        self.say(f"  FLUX adapter with weight_type style_transfer -> {why}")
        self.keep()

    def leak(self) -> None:
        self.say("== leak check: processors after the runs, and a plain render after every adapter render")
        entry = self.c.models._entries.get(self.dev.key)
        if entry is not None:
            procs = entry.module.attn_processors.values()
            self.say(f"  transformer processors now: {sorted({type(p).__name__ for p in procs})}; "
                     f"FluxIpProcessor left installed: {sum(isinstance(p, FluxIpProcessor) for p in procs)}")
            hooks = [*entry.module._forward_pre_hooks.values(), *entry.module._forward_hooks.values()]
            self.say(f"  regional composite hooks left on the transformer: "
                     f"{sum(isinstance(getattr(h, '__self__', None), RegionalComposite) for h in hooks)} (root hooks {len(hooks)})")
        self.sample(self.pos, "render-plain-after", "plain after the adapter renders")
        self.say(f"  plain after vs baseline: {self.latents['render-plain-after']} vs {self.latents['render-plain']} -> "
                 f"{self.same('render-plain-after')}")
        self.keep()

    def modes(self) -> None:
        self.say("== memory modes: reference 1 at 0.7 per mode, every model on the CPU first")
        p = self.adapter(self.pos, self.style, weight=0.7)
        rows = []
        for mode in ("gpu", "model_offload", "sequential_offload"):
            self.h.set_mode(mode)
            release_pinned_memory()
            torch.cuda.reset_peak_memory_stats()
            reset_peak()
            r, ms = self.sample(p, f"render-mode-{mode}", f"IP-Adapter 0.7, {mode}")
            m = ram()
            rows.append((mode, r.peak, ms, r.ms, m))
            self.say(f"  {mode}: peak VRAM {r.peak:.2f} GiB, median {ms:.0f} ms per step, sampler {r.ms / 1000:.1f} s, host RSS {m['rss']:.1f} GiB "
                     f"(peak {m['peak']:.1f}), pinned {m['pinned']:.1f} GiB, latent {self.latents[f'render-mode-{mode}']}")
            self.sheet.pop()
        self.h.set_mode("auto")
        release_pinned_memory()
        self.say("  | mode | peak VRAM GiB | median ms/step | sampler s | host peak RSS GiB |")
        for mode, peak, ms, total, m in rows:
            self.say(f"  | {mode} | {peak:.2f} | {ms:.0f} | {total / 1000:.1f} | {m['peak']:.1f} |")
        same = len({self.latents[f'render-mode-{m}'] for m, *_ in rows}) == 1
        self.say(f"  latents across modes: {'IDENTICAL' if same else 'DIFFERENT'}")
        self.keep()

    def gguf(self) -> None:
        self.say("== GGUF Q8_0 base instead of the fp8 file: plain, IP-Adapter 1, IP-Adapter 1 + canny 0.7")
        self.forget(self.dev)
        self.say(f"  host RAM after unloading the fp8 transformer: RSS {ram()['rss']:.1f} GiB")
        model = self.node(self.c, "LoadDiffusionModel", file=self.file("gguf", "diffusion_model")).outputs["model"]
        cells = []
        for name, pos, label in (("render-plain", self.pos, "plain"), ("render-ip-w1", self.adapter(self.pos, self.style, weight=1.0), "IP-Adapter 1"),
                                 ("render-control-ip", getattr(self, "both", None), "canny 0.7 + IP-Adapter 1")):
            if pos is None:
                continue
            self.sample(pos, f"gguf-{name}", f"Q8_0 base, {label}", model=model)
            if name in self.results:
                self.say(f"  Q8_0 vs fp8 base ({label}): {self.mad(f'gguf-{name}', name)}")
                cells += [(to_pil(self.results[name][0]), f"fp8 base, {label}"), (self.sheet[-1][0], f"Q8_0 base, {label}")]
        self.sample(self.pos, "gguf-render-plain-after", "Q8_0 base, plain after", model=model)
        self.say(f"  Q8_0 plain after the adapter renders: {self.same('gguf-render-plain-after', 'gguf-render-plain')}")
        self.sheet.pop()
        labelled_sheet(cells, columns=2, cell=512).save(self.out / "fp8-vs-gguf.png")
        self.gguf_model = model
        self.keep()

    def diff(self) -> None:
        from leaxer_control.tools.gate_ct6_diff import differential

        self.say("== differential against diffusers' FLUX IP-Adapter (FluxIPAdapterAttnProcessor, ImageProjection)")
        handle = getattr(self, "gguf_model", None) or self.dev
        entry = self.c.models.materialize(handle)
        with self.c.models.use(entry, device=torch.device("cuda")):
            for line in differential(entry.module, Path(self.a.ip), Path(self.a.encoder), torch.device("cuda"), self.style,
                                     self.pos.entries[0]):
                self.say("  " + line)
        self.keep()

    def finish(self) -> None:
        if self.sheet:
            labelled_sheet(self.sheet, columns=6, cell=384).save(self.out / "contact-sheet.png")
        self.say(f"max VRAM allocated in the process: {torch.cuda.max_memory_allocated() / GIB:.2f} GiB; host {ram()}")
        self.keep()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("dev", "gguf", "clip_l", "t5", "ae", "ip", "encoder", "vit_h", "canny_cn", "style", "portrait", "photo", "out"):
        ap.add_argument("--" + name.replace("_", "-"), dest=name, required=name != "vit_h")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--only", default=",".join(SECTIONS))
    a = ap.parse_args()
    g = Gate(a)
    picked = a.only.split(",")
    try:
        for s in ["base", *[x for x in SECTIONS if x != "base" and x in picked]]:
            getattr(g, s)()
    finally:
        g.finish()


if __name__ == "__main__":
    main()
