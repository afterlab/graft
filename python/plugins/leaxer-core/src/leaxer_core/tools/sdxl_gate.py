"""SDXL parity gate (self-consistency; no outside reference renders needed).

    python -m leaxer_core.tools.sdxl_gate --eps <eps.safetensors> --vpred <vpred-ztsnr.safetensors> \
        --locon <locon.safetensors> --vae <vae.safetensors> --vae-no-encoder <vae-no-encoder.safetensors> \
        --out <evidence dir>

Renders and prints: an eps and a v-pred/zero-terminal-SNR checkpoint x three samplers (euler / normal,
dpmpp_2m / karras, dpmpp_2m_sde / karras) with fixed seeds; the same seed twice (latent hashes);
euler at 1x / 2x / 4x / 8x the steps against dpmpp_2m (latent RMS distance); prompt weighting, BREAK
and clip skip; a LoCon merged through the traced key map (mapping report, strength 0 and 1, unmerge
restores the base image bit-exactly); decodes of one latent through the checkpoint VAE and through
both kinds of decoder-only VAE files. Run it under the GPU lock.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from leaxer_core.configs import clip_tokenizer, load_config
from leaxer_core.loading.keymap import trace_ldm_unet
from leaxer_core.loading.state_dict import open_state_dict, read_header
from leaxer_core.loading.vae import load_vae
from leaxer_core.sampling.samplers import cpu_noise
from leaxer_core.tools.parity.images import grid, rms, tensor_hash
from leaxer_core.tools.parity.lora import build_index, map_adapters, merge, unmerge
from leaxer_core.tools.parity.rig import SdxlRig
from leaxer_core.conditioning.sdxl_text import tokenize_prompt
from leaxer_core.tools.lora_report import print_report

def pool(latent: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.avg_pool2d(latent, 8)


PROMPT = "1girl, solo, silver hair, red eyes, school uniform, cherry blossoms, outdoors, looking at viewer, masterpiece, best quality"
NEGATIVE = "lowres, bad anatomy, bad hands, text, watermark, worst quality, low quality, blurry"
SAMPLERS = (("euler", "normal"), ("dpmpp_2m", "karras"), ("dpmpp_2m_sde", "karras"))


class Gate:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.rows: dict[str, list] = {}

    def save(self, image, name: str) -> None:
        image.save(self.out / f"{name}.png")
        print(f"  wrote {name}.png")

    def kw(self, cfg: float, **over) -> dict:
        base = dict(steps=self.args.steps, cfg=cfg, seed=self.args.seed, width=self.args.size, height=self.args.size)
        base.update(over)
        return base

    # -- sections ---------------------------------------------------------------------------------

    def samplers(self, rig: SdxlRig, label: str, cfg: float, pos, neg) -> dict:
        print(f"== samplers on the {label} checkpoint (seed {self.args.seed}, {self.args.steps} steps, cfg {cfg})")
        renders = {}
        for sampler, scheduler in SAMPLERS:
            r = rig.render(pos, neg, sampler=sampler, scheduler=scheduler, **self.kw(cfg))
            renders[sampler] = r
            print(f"  {sampler:13s} {scheduler:7s} latent {r.latent_hash}  {r.seconds:5.1f} s  {r.model_calls} UNet calls")
            self.save(r.image, f"{label}-{sampler}-{scheduler}")
        self.rows[label] = [renders[s].image for s, _ in SAMPLERS]
        return renders

    def determinism(self, rig: SdxlRig, label: str, cfg: float, pos, neg, first: dict) -> None:
        print(f"== same seed twice on the {label} checkpoint")
        shape = (1, 4, self.args.size // 8, self.args.size // 8)
        batch = cpu_noise(self.args.seed, (3, *shape[1:]))
        replay = cpu_noise(self.args.seed, shape, start_index=2)
        print(f"  CPU noise: batch item 2 {tensor_hash(batch[2:])}, item 2 drawn alone {tensor_hash(replay)}, on GPU {tensor_hash(replay.cuda())}")
        for sampler, scheduler in SAMPLERS:
            again, _ = rig.sample(pos, neg, sampler=sampler, scheduler=scheduler, **self.kw(cfg))
            h = tensor_hash(again)
            same = "identical" if h == first[sampler].latent_hash else "DIFFERENT"
            print(f"  {sampler:13s} run 1 {first[sampler].latent_hash}  run 2 {h}  -> {same}")

    def convergence(self, rig: SdxlRig, label: str, cfg: float, pos, neg) -> None:
        """Distances to a fine dpmpp_2m reference; cfg 1 shows the solver orders on a smooth ODE, the
        working cfg shows the (slower) convergence of the stiffer guided ODE and gives the image strip."""
        n = self.args.conv_steps
        steps = [n, 2 * n, 4 * n, 8 * n]
        for c in (1.0, cfg):
            print(f"== euler vs dpmpp_2m convergence on the {label} checkpoint (karras, cfg {c}; reference dpmpp_2m at {8 * n} steps)")
            print("   latent RMS distance, full resolution / 8x average-pooled (composition)")
            runs = {}
            for sampler in ("dpmpp_2m", "euler"):
                for k in steps:
                    runs[sampler, k], _ = rig.sample(pos, neg, sampler=sampler, scheduler="karras", **self.kw(c, steps=k))
            ref = runs["dpmpp_2m", 8 * n]
            for k in steps:
                e, d = runs["euler", k], runs["dpmpp_2m", k]
                line = f"  {k:4d} steps: euler->ref {rms(e, ref):.4f} / {rms(pool(e), pool(ref)):.4f}"
                if k < 8 * n:
                    line += f"   dpmpp_2m->ref {rms(d, ref):.4f} / {rms(pool(d), pool(ref)):.4f}"
                if k > n:
                    d_half = runs["dpmpp_2m", k // 2]
                    line += f"   euler {k} vs dpmpp_2m {k // 2}: {rms(e, d_half):.4f} / {rms(pool(e), pool(d_half)):.4f}"
                print(line)
        images = [rig.decode(runs["dpmpp_2m", n])] + [rig.decode(runs["euler", k]) for k in steps] + [rig.decode(ref)]
        cols = [f"dpmpp_2m {n}"] + [f"euler {k}" for k in steps] + [f"dpmpp_2m {8 * n} (ref)"]
        self.save(grid([images], [f"{label} cfg {cfg}"], cols, cell=320), f"{label}-convergence")

    def text(self, rig: SdxlRig, label: str, cfg: float, neg) -> None:
        print("== prompt weighting, BREAK and clip skip")
        weighted = "1girl, solo, (silver hair:1.4), red eyes, [school uniform], ((cherry blossoms)), outdoors, looking at viewer"
        broken = "1girl, solo, silver hair, red eyes BREAK school uniform, cherry blossoms, outdoors BREAK looking at viewer"
        long = ", ".join([PROMPT] * 4)
        tok = clip_tokenizer()
        first = tokenize_prompt(weighted)[0][:12]
        print(f"  first tokens of the weighted prompt: {[(tok.convert_ids_to_tokens(t), round(w, 3)) for t, w in first]}")
        for text in (weighted, broken, long):
            chunks = tokenize_prompt(text)
            sizes = [len(c) for c in chunks]
            ws = sorted({round(w, 4) for c in chunks for _, w in c})
            print(f"  {text[:70]!r}...: {len(chunks)} chunk(s) of {sizes} tokens, weights {ws}")
        base = rig.encode(PROMPT)
        cases = {
            "plain": base,
            "weighted (comfy)": rig.encode(weighted),
            "weighted (a1111)": rig.encode(weighted, weighting="a1111"),
            "BREAK": rig.encode(broken),
            "clip skip -1": rig.encode(PROMPT, last_layer=-1),
        }
        for name, t in cases.items():
            print(f"  {name:17s} context {tuple(t.context.shape)} pooled {tuple(t.pooled.shape)} hash {tensor_hash(t.context)}")
        for name in ("plain", "clip skip -1"):
            ctx = cases[name].context
            print(f"  {name:17s} context RMS: CLIP-L part {float(ctx[..., :768].pow(2).mean().sqrt()):.3f}, CLIP-G part {float(ctx[..., 768:].pow(2).mean().sqrt()):.3f}")
        cos = torch.nn.functional.cosine_similarity(base.context.flatten(), cases["clip skip -1"].context.flatten(), dim=0)
        print(f"  clip skip -2 (default) vs -1: context cosine {float(cos):.4f}; pooled identical: {torch.equal(base.pooled, cases['clip skip -1'].pooled)}")
        images = []
        for name, t in cases.items():
            r = rig.render(t, neg, sampler="dpmpp_2m", scheduler="karras", **self.kw(cfg))
            images.append(r.image)
            print(f"  render {name:17s} latent {r.latent_hash}")
        self.save(grid([images], [label], list(cases), cell=320), f"{label}-text")

    def locon(self, rig: SdxlRig, label: str, cfg: float, pos, neg, base_hash: str) -> None:
        path = self.args.locon
        print("== LoCon through the traced key map")
        tensors_info, meta = read_header(path)
        traced = trace_ldm_unet(rig.ckpt.unet_ldm_shapes, load_config("sdxl", "unet"))
        index = build_index(traced, rig.models)
        matches, report = map_adapters({k: v.shape for k, v in tensors_info.items()}, index, rig.models)
        print_report(f"  LoCon file (network module {meta.get('ss_network_module', '?')})", report)
        if not report.ok:
            raise SystemExit("LoCon mapping is not clean; refusing to render")
        tensors = open_state_dict(path)
        images = []
        for strength in (0.5, 1.0):
            backups = merge(rig.models, tensors, matches, strength_model=strength, strength_clip=strength)
            p, n = rig.encode(PROMPT), rig.encode(NEGATIVE)
            r = rig.render(p, n, sampler="dpmpp_2m", scheduler="karras", **self.kw(cfg))
            print(f"  strength {strength}: {len(backups)} weights merged, latent {r.latent_hash}")
            images.append(r.image)
            unmerge(backups)
        r = rig.render(pos, neg, sampler="dpmpp_2m", scheduler="karras", **self.kw(cfg))
        restored = "identical" if r.latent_hash == base_hash else "DIFFERENT"
        print(f"  after unmerge: latent {r.latent_hash} vs base {base_hash} -> {restored}")
        self.save(grid([[r.image] + images], [label], ["strength 0 (unmerged)", "LoCon 0.5", "LoCon 1.0"], cell=384), f"{label}-locon")

    def vaes(self, rig: SdxlRig, label: str, latent: torch.Tensor) -> None:
        print("== decoder-only VAEs (one latent, three decoders)")
        images, cols = [rig.decode(latent)], ["checkpoint VAE"]
        print(f"  checkpoint VAE: layout {rig.ckpt.vae_layout.kind}, encoder capability {rig.ckpt.vae_layout.encoder}")
        hashes = {}
        for tag, path in (("file with encoder", self.args.vae), ("file without encoder", self.args.vae_no_encoder)):
            vae, layout = load_vae(open_state_dict(path), device="cuda", dtype=torch.bfloat16)
            on_meta = sum(p.is_meta for p in vae.parameters())
            img = rig.decode(latent, vae)
            hashes[tag] = tensor_hash(torch.from_numpy(np.array(img)))
            print(f"  {tag}: layout {layout.kind}, encoder capability {layout.encoder}, params left on meta {on_meta}, image {hashes[tag]}")
            images.append(img)
            cols.append(tag)
            del vae
        same = hashes["file with encoder"] == hashes["file without encoder"]
        print(f"  same decoder weights, both kinds -> decoded images {'identical' if same else 'DIFFERENT'}")
        self.save(grid([images], [label], cols, cell=384), f"{label}-vae-decoders")

    # -- run --------------------------------------------------------------------------------------

    def run_checkpoint(self, path: str, label: str, cfg: float, extra: bool) -> None:
        torch.cuda.reset_peak_memory_stats()
        rig = SdxlRig(path)
        pred = rig.ckpt.prediction
        print(f"## {label}: loaded in {rig.load_seconds:.1f} s, prediction {pred.label}, sigma_max {float(rig.schedule.sigma_max):.2f}")
        pos, neg = rig.encode(PROMPT), rig.encode(NEGATIVE)
        first = self.samplers(rig, label, cfg, pos, neg)
        self.determinism(rig, label, cfg, pos, neg, first)
        self.convergence(rig, label, cfg, pos, neg)
        if extra:
            self.text(rig, label, cfg, neg)
        else:
            self.locon(rig, label, cfg, pos, neg, first["dpmpp_2m"].latent_hash)
            self.vaes(rig, label, first["dpmpp_2m"].latent)
        print(f"  peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        rig.close()

    def run(self) -> None:
        start = time.perf_counter()
        self.run_checkpoint(self.args.eps, "eps", self.args.cfg_eps, extra=True)
        self.run_checkpoint(self.args.vpred, "vpred-ztsnr", self.args.cfg_vpred, extra=False)
        cols = [f"{s} / {k}" for s, k in SAMPLERS]
        self.save(grid(list(self.rows.values()), list(self.rows), cols, cell=512), "grid-samplers")
        print(f"done in {time.perf_counter() - start:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eps", required=True, help="eps-prediction SDXL checkpoint")
    ap.add_argument("--vpred", required=True, help="v-prediction + zero-terminal-SNR SDXL checkpoint")
    ap.add_argument("--locon", required=True, help="LyCORIS LoCon for the v-pred checkpoint")
    ap.add_argument("--vae", required=True, help="decoder-only VAE file that still carries an encoder")
    ap.add_argument("--vae-no-encoder", required=True, help="VAE file without encoder keys")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--conv-steps", type=int, default=20)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--cfg-eps", type=float, default=5.5)
    ap.add_argument("--cfg-vpred", type=float, default=4.5)
    Gate(ap.parse_args()).run()


if __name__ == "__main__":
    main()
