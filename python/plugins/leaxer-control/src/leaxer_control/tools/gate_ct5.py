"""CT5 gate: IP-Adapter for SDXL through the worker's executor (run under the GPU lock).

    python -m leaxer_control.tools.gate_ct5 --ckpt <sdxl.safetensors> --encoder <clip-vision-vit-h/model.safetensors> \
        --base <ipadapter-sdxl-base.safetensors> --plus <ipadapter-sdxl-plus.safetensors> \
        --face <ipadapter-sdxl-plus-face.safetensors> --canny-cn <controlnet-sdxl-canny.safetensors> \
        --photo <photo> --portrait <portrait> --second <second reference> --out <dir> \
        [--vit-l <clip-vision-vit-l/model.safetensors>] [--flux-ip <ipadapter-flux.safetensors>] [--only base,sweep,...]

Every step is a real node on the in-process worker host: LoadCheckpoint, TextEncodeSDXL, LoadImage, Canny, ApplyIPAdapter,
ApplyControlNet, EmptyLatent, Sampler, VAEDecode. Until lane nodes lands the sampler hook, `seam_shim` stands in for it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import leaxer as lx
import torch

from leaxer_control.ipadapter.attention import IpProcessor
from leaxer_control.tools.gate_ct3_support import GIB, Hosts, img, labelled_sheet, short
from leaxer_core.image.gate_host import SinkHost
from leaxer_core.image.tensors import to_pil

SEED = 20261212
W = H = 1024
PROMPT = "1girl, solo, standing, outdoors, street, day, looking at viewer, upper body, masterpiece, best quality"
FACE_PROMPT = "1woman, old woman, portrait, upper body, glasses, smile, looking at viewer, garden, masterpiece, best quality"
PAIR_PROMPT = "2girls, standing, side by side, outdoors, street, day, full body, masterpiece, best quality"
NEGATIVE = "lowres, worst quality, low quality, blurry, text, watermark, signature, bad anatomy"
SECTIONS = ["base", "sweep", "types", "kinds", "face", "multi", "mask", "control", "window", "modes", "refuse", "leak", "diff"]


class Gate:
    def __init__(self, a: argparse.Namespace):
        self.a, self.out = a, Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        torch.cuda.init()
        self.h = Hosts(self.out)
        self.c, self.p = self.h.core, self.h.control
        self.say = self.h.say
        self.say(f"sampler hook: {'gate stand-in (seam_shim; lane nodes has not landed the hook)' if self.h.shim else 'leaxer_core.sampling.extensions'}")
        self.results: dict[str, torch.Tensor] = {}
        self.sheet: list = []

    # -- building blocks --

    def node(self, host, name, **kw):
        return self.h.run(host, name, **kw)

    def file(self, which: str, kind: str):
        return SinkHost.model_file(Path(getattr(self.a, which)), kind, f"{which} {kind}")

    def encode(self, text: str):
        return self.node(self.c, "TextEncodeSDXL", clip=(self.ck["clip"], "Clip<sdxl>"), text=text, width=W, height=H,
                         target_width=W, target_height=H).outputs["conditioning"]

    def adapter(self, pos, neg, which: str, images, **kw):
        out = self.node(self.p, "ApplyIPAdapter", positive=(pos, "Conditioning<sdxl>"), negative=(neg, "Conditioning<sdxl>"),
                        ipadapter=self.file(which, "ipadapter"), clip_vision=self.file("encoder", "clip_vision"), images=img(images),
                        **kw).outputs
        return out["positive"], out["negative"]

    def render(self, pos, neg, name: str, label: str) -> torch.Tensor:
        r = self.node(self.c, "Sampler", model=(self.ck["model"], "Model<sdxl>"), positive=(pos, "Conditioning<sdxl>"),
                      negative=(neg, "Conditioning<sdxl>"), latent=(self.latent, "Latent<sdxl>"), seed=SEED, steps=self.a.steps, cfg=5.0,
                      sampler="dpmpp_2m", scheduler="karras", denoise=1.0)
        lat = r.outputs["latent"].samples
        self.hashes[name] = short(lat)
        self.say(f"  -> {label}: latent {short(lat)}, {r.ms} ms, peak VRAM {r.peak:.2f} GiB")
        image = self.node(self.c, "VAEDecode", quiet=True, vae=(self.ck["vae"], "Vae<sdxl>"),
                          latent=(r.outputs["latent"], "Latent<sdxl>")).outputs["image"].tensor
        self.results[name] = image
        self.sheet.append((self.h.save(image, f"{name}.png"), label))
        return image

    def same(self, name: str, other: str) -> str:
        return "IDENTICAL" if self.hashes[name] == self.hashes[other] else "DIFFERENT"

    def compare(self, names: list[tuple[str, str]], file: str, columns: int = 4) -> None:
        labelled_sheet([(to_pil(self.results[n][0]), label) for n, label in names], columns=columns).save(self.out / file)

    def load(self, which: str) -> torch.Tensor:
        path = Path(getattr(self.a, which))
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        t = self.node(self.c, "LoadImage", quiet=True, file=SinkHost.file(path, mime)).outputs["image"].tensor
        self.results[f"input-{which}"] = t
        self.sheet.append((self.h.save(t, f"input-{which}.png"), f"reference: {which}"))
        return t

    # -- sections --

    def base(self) -> None:
        self.say("== base: checkpoint, prompts, references, plain render")
        self.hashes: dict[str, str] = {}
        self.ck = self.node(self.c, "LoadCheckpoint", ckpt=SinkHost.model_file(Path(self.a.ckpt), "checkpoint")).outputs
        self.pos, self.neg = self.encode(PROMPT), self.encode(NEGATIVE)
        self.photo, self.portrait, self.second = self.load("photo"), self.load("portrait"), self.load("second")
        self.latent = self.node(self.c, "EmptyLatent", quiet=True, arch="sdxl", preset="custom", width=W, height=H).outputs["latent"]
        self.render(self.pos, self.neg, "render-plain", "plain (baseline)")

    def sweep(self) -> None:
        self.say("== weight sweep: plus adapter, photo reference, linear, weight 0 / 0.5 / 1")
        for w in (0.0, 0.5, 1.0):
            p, n = self.adapter(self.pos, self.neg, "plus", self.photo, weight=w)
            self.render(p, n, f"render-plus-w{w:g}", f"plus, photo, weight {w:g}")
        self.say(f"  weight 0 vs baseline: {self.same('render-plus-w0', 'render-plain')}")
        self.compare([("input-photo", "reference"), ("render-plain", "plain"), ("render-plus-w0", "weight 0"),
                      ("render-plus-w0.5", "weight 0.5"), ("render-plus-w1", "weight 1")], "sweep.png", columns=5)

    def types(self) -> None:
        self.say("== weight types: plus, photo reference, weight 1")
        for wt in ("style_transfer", "composition", "style_and_composition", "strong_style_transfer", "ease_in", "weak_input"):
            p, n = self.adapter(self.pos, self.neg, "plus", self.photo, weight=1.0, weight_type=wt, weight_composition=1.0)
            self.render(p, n, f"render-type-{wt}", f"plus, {wt}")
        self.compare([("input-photo", "reference"), ("render-plain", "plain"), ("render-plus-w1", "linear"),
                      ("render-type-style_transfer", "style_transfer"), ("render-type-composition", "composition"),
                      ("render-type-style_and_composition", "style_and_composition"), ("render-type-strong_style_transfer", "strong_style_transfer"),
                      ("render-type-ease_in", "ease_in"), ("render-type-weak_input", "weak_input")], "types.png", columns=3)

    def kinds(self) -> None:
        self.say("== plus vs base: photo reference, weight 1, linear; and crop modes on the base adapter")
        p, n = self.adapter(self.pos, self.neg, "base", self.photo, weight=1.0)
        self.render(p, n, "render-base-w1", "base, photo, weight 1")
        p, n = self.adapter(self.pos, self.neg, "base", self.photo, weight=1.0, crop="pad", noise=0.3)
        self.render(p, n, "render-base-w1-pad-noise", "base, pad crop, uncond noise 0.3")
        self.compare([("input-photo", "reference"), ("render-plus-w1", "plus"), ("render-base-w1", "base"),
                      ("render-base-w1-pad-noise", "base, pad + noise 0.3")], "plus-vs-base.png")

    def face(self) -> None:
        self.say("== plus-face on a portrait reference")
        pos = self.encode(FACE_PROMPT)
        self.render(pos, self.neg, "render-face-plain", "portrait prompt, no adapter")
        for w in (0.7, 1.0):
            p, n = self.adapter(pos, self.neg, "face", self.portrait, weight=w)
            self.render(p, n, f"render-face-w{w:g}", f"plus-face, portrait, weight {w:g}")
        self.compare([("input-portrait", "reference"), ("render-face-plain", "no adapter"), ("render-face-w0.7", "plus-face 0.7"),
                      ("render-face-w1", "plus-face 1")], "face.png")

    def multi(self) -> None:
        self.say("== two references (photo + second), plus, weight 0.8: concat vs average vs weighted norm_average")
        pair = torch.cat([self.photo, torch.nn.functional.interpolate(self.second.permute(0, 3, 1, 2), size=self.photo.shape[1:3],
                                                                      mode="bilinear", antialias=True).permute(0, 2, 3, 1)])
        p, n = self.adapter(self.pos, self.neg, "plus", self.second, weight=0.8)
        self.render(p, n, "render-second-only", "plus, second reference only")
        for mode, weights in (("concat", ""), ("average", ""), ("norm_average", "0.25, 0.75")):
            p, n = self.adapter(self.pos, self.neg, "plus", pair, weight=0.8, combine=mode, image_weights=weights)
            self.say(f"  {mode}: positive tokens {tuple(p.entries[0].extras['ip_adapter.0.tokens'].shape)}, "
                     f"negative {tuple(n.entries[0].extras['ip_adapter.0.tokens'].shape)}")
            self.render(p, n, f"render-multi-{mode}", f"photo + second, {mode} {weights}".strip())
        self.compare([("input-photo", "reference 1"), ("input-second", "reference 2"), ("render-second-only", "reference 2 only"),
                      ("render-multi-concat", "concat"), ("render-multi-average", "average"), ("render-multi-norm_average", "norm_average 0.25/0.75")],
                     "multi.png", columns=3)

    def mask(self) -> None:
        self.say("== attention mask: plus, second reference, weight 1, left half vs right half, two-girl prompt")
        pos = self.encode(PAIR_PROMPT)
        self.render(pos, self.neg, "render-pair-plain", "two girls, no adapter")
        p, n = self.adapter(pos, self.neg, "plus", self.second, weight=1.0)
        self.render(p, n, "render-pair-full", "two girls, adapter everywhere")
        for side in ("left", "right"):
            m = torch.zeros(1, H, W)
            m[:, :, : W // 2] = 1.0 if side == "left" else 0.0
            m[:, :, W // 2:] = 0.0 if side == "left" else 1.0
            p, n = self.adapter(pos, self.neg, "plus", self.second, weight=1.0, attn_mask=(lx.MaskValue(m), "Mask"))
            image = self.render(p, n, f"render-mask-{side}", f"two girls, adapter masked to the {side} half")
            d = (image - self.results["render-pair-plain"]).abs()
            self.say(f"  {side}-masked vs plain: mean abs diff left half {float(d[:, :, : W // 2].mean()) * 255:.2f}/255, "
                     f"right half {float(d[:, :, W // 2:].mean()) * 255:.2f}/255")
        self.compare([("input-second", "reference"), ("render-pair-plain", "no adapter"), ("render-pair-full", "adapter, no mask"),
                      ("render-mask-left", "mask: left half"), ("render-mask-right", "mask: right half")], "mask.png", columns=5)

    def control(self) -> None:
        self.say("== IP-Adapter + ControlNet: canny of the photo (0.7) with the plus adapter on the second reference (0.8)")
        canny = self.node(self.p, "Canny", image=img(self.photo), low=100, high=200, resolution=1024).outputs["map"].tensor
        self.results["map-canny"] = canny
        self.h.save(canny, "map-canny.png")
        cp = self.node(self.p, "ApplyControlNet", positive=(self.pos, "Conditioning<sdxl>"), negative=(self.neg, "Conditioning<sdxl>"),
                       control_net=SinkHost.model_file(Path(self.a.canny_cn), "controlnet", "canny ControlNet"), image=img(canny),
                       strength=0.7).outputs
        self.render(cp["positive"], cp["negative"], "render-control-only", "canny 0.7 only")
        p, n = self.adapter(self.pos, self.neg, "plus", self.second, weight=0.8)
        self.render(p, n, "render-ip-second-0.8", "plus 0.8 on reference 2 only")
        p, n = self.adapter(cp["positive"], cp["negative"], "plus", self.second, weight=0.8)
        self.say(f"  entries carry control {len(p.entries[0].extras['control'])} + ip_adapter {len(p.entries[0].extras['ip_adapter'])}")
        self.render(p, n, "render-control-ip", "canny 0.7 + plus 0.8 (reference 2)")
        self.compare([("map-canny", "canny map"), ("input-second", "reference 2"), ("render-control-only", "ControlNet only"),
                      ("render-ip-second-0.8", "IP-Adapter only"), ("render-control-ip", "ControlNet + IP-Adapter")], "control-ip.png", columns=5)

    def window(self) -> None:
        self.say("== sigma window: plus, photo, weight 1, active on 0-0.5 and on 0.5-1 of the schedule")
        for lo, hi in ((0.0, 0.5), (0.5, 1.0)):
            p, n = self.adapter(self.pos, self.neg, "plus", self.photo, weight=1.0, start_percent=lo, end_percent=hi)
            self.render(p, n, f"render-window-{lo:g}-{hi:g}", f"plus 1, window {lo:g}-{hi:g}")
        self.compare([("render-plain", "plain"), ("render-plus-w1", "window 0-1"), ("render-window-0-0.5", "window 0-0.5"),
                      ("render-window-0.5-1", "window 0.5-1")], "window.png")

    def modes(self) -> None:
        self.say("== memory modes: plus 0.5 on the photo per mode (every model on the CPU first), latents against the gpu-mode sweep render")
        p, n = self.adapter(self.pos, self.neg, "plus", self.photo, weight=0.5)
        for mode in ("model_offload", "sequential_offload"):
            self.h.set_mode(mode)
            self.render(p, n, f"render-mode-{mode}", f"plus 0.5, {mode}")
            self.say(f"  {mode} vs gpu: {self.same(f'render-mode-{mode}', 'render-plus-w0.5')}")
        self.h.set_mode("gpu")

    def refuse(self) -> None:
        self.say("== refusals")
        if self.a.vit_l:
            why = self.h.refused(self.p, "ApplyIPAdapter", positive=(self.pos, "Conditioning<sdxl>"), ipadapter=self.file("plus", "ipadapter"),
                                 clip_vision=self.file("vit_l", "clip_vision"), images=img(self.photo))
            self.say(f"  plus adapter with a ViT-L encoder -> {why}")
        if self.a.flux_ip:
            why = self.h.refused(self.p, "ApplyIPAdapter", positive=(self.pos, "Conditioning<sdxl>"), ipadapter=self.file("flux_ip", "ipadapter"),
                                 clip_vision=self.file("encoder", "clip_vision"), images=img(self.photo))
            self.say(f"  FLUX adapter file -> {why}")
        why = self.h.refused(self.p, "ApplyIPAdapter", positive=(self.pos, "Conditioning<sdxl>"), ipadapter=self.file("plus", "ipadapter"),
                             clip_vision=self.file("encoder", "clip_vision"), images=img(self.photo), image_weights="1, 2, 3")
        self.say(f"  three image_weights for one reference -> {why}")

    def leak(self) -> None:
        self.say("== leak check: processors after the runs, and a plain render after every adapter render")
        unet = self.c.models._entries[self.ck["model"].key].module if self.ck["model"].key in self.c.models._entries else None
        if unet is not None:
            left = sum(isinstance(p, IpProcessor) for p in unet.attn_processors.values())
            kinds = sorted({type(p).__name__ for p in unet.attn_processors.values()})
            self.say(f"  UNet processors now: {kinds}; IpProcessor left installed: {left}")
        self.render(self.pos, self.neg, "render-plain-after", "plain after the adapter renders")
        self.say(f"  plain after vs baseline: {self.same('render-plain-after', 'render-plain')} "
                 f"({self.hashes['render-plain-after']} vs {self.hashes['render-plain']})")

    def diff(self) -> None:
        from leaxer_control.tools.gate_ct5_diff import differential

        self.say("== differential against diffusers' IP-Adapter implementation")
        unet = self.c.models._entries[self.ck["model"].key].module
        for line in differential(unet, Path(self.a.plus), Path(self.a.base), Path(self.a.encoder), torch.device("cuda"),
                                 self.photo):
            self.say("  " + line)

    def finish(self) -> None:
        if self.sheet:
            labelled_sheet(self.sheet, columns=6).save(self.out / "contact-sheet.png")
        self.say(f"max VRAM allocated in the process: {torch.cuda.max_memory_allocated() / GIB:.2f} GiB")
        self.h.keep_log("gate_ct5.log")


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("ckpt", "encoder", "base", "plus", "face", "canny_cn", "photo", "portrait", "second", "out", "vit_l", "flux_ip"):
        ap.add_argument("--" + name.replace("_", "-"), dest=name, required=name not in ("vit_l", "flux_ip"))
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
