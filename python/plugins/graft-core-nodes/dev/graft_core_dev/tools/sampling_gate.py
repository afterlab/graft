"""Sampling gate: the sampling nodes (Sampler, SamplerAdvanced, SetFlowShift) on real models through the
worker's executor (in-process host, see `node_harness`).

    python -m graft_core_dev.tools.sampling_gate --eps <eps.safetensors> --vpred <vpred-ztsnr.safetensors> \
        --schnell <schnell transformer> --dev <dev transformer> --clip-l <file> --t5 <fp16 file> --ae <file> \
        --out <evidence dir> [--only schedules,noise,sdxl,schnell,schnell-chain,dev]

Sections: (1) every scheduler's sigmas for eps, v-ztsnr, FLUX dev (1024x1024) and schnell, and the flow
schedules against the reference implementation's grid; (2) initial noise hashes on the CPU and after the
move to CUDA; (3) per SDXL checkpoint: the 8 samplers x 6 schedulers grid, the node path against the N1
gate path for the same settings, preview frames, cache-off re-runs, two chained advanced samplers against
one full run, CFG rescale, combined conditioning entries, img2img and inpaint; (4) FLUX schnell: the same
grid in 4 steps, the node path against the N2 gate path, previews, re-runs, chaining; (5) FLUX dev:
SetFlowShift dynamic and fixed against the N2 gate path; (6, on request: schnell-chain) FLUX schnell euler and
uni_pc chained through SamplerAdvanced with leftover noise against one run. Run it under the GPU lock.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from graft_worker import noise as worker_noise

import graft as g
from graft_core.flux.sampling import flow_sigmas
from graft_core.sampling.model_sampling import DiscreteSchedule, FlowSchedule, resolution_mu
from graft_core.sampling.samplers import SAMPLERS
from graft_core_dev.tools.helpers import run_sampler
from graft_core.sampling.schedulers import SCHEDULERS, make_sigmas
from graft_core_dev.tools.gate_models import SdxlModels
from graft_core_dev.tools.gate_runner import GateRun, Sampled, same
from graft_core_dev.tools.parity.denoise import SdxlDenoiser
from graft_core_dev.tools.parity.images import grid, tensor_hash
from graft_core.conditioning.sdxl_text import encode_sdxl
from graft_core_dev.tools.sdxl_gate import NEGATIVE, PROMPT
from graft_core.sampling.models import size_ids

SEED, SIZE, STEPS = 20261212, 1024, 28
N1_PAIRS = (("euler", "normal"), ("dpmpp_2m", "karras"), ("dpmpp_2m_sde", "karras"))
OTHER = "1girl, solo, short black hair, green eyes, red kimono, autumn leaves, temple, looking at viewer, masterpiece, best quality"


def schedules_section() -> None:
    print("== schedulers (8 steps)")
    cases = [("eps", DiscreteSchedule()), ("v-ztsnr", DiscreteSchedule(ztsnr=True, prediction="v")),
             ("flux dev 1024x1024", FlowSchedule(resolution_mu(1024, 1024))), ("flux schnell", FlowSchedule(None))]
    for label, ms in cases:
        print(f"  {label}: sigma_max {float(ms.sigma_max):.6g}, sigma_min {float(ms.sigma_min):.6g}")
        for name in SCHEDULERS:
            print(f"    {name:12s} {[round(float(s), 4) for s in make_sigmas(ms, name, 8)]}")
    for label, ms, steps, mu in (("schnell", FlowSchedule(None), 4, None), ("dev 1024x1024", cases[2][1], 20, resolution_mu(1024, 1024))):
        diff = (make_sigmas(ms, "simple", steps) - flow_sigmas(steps, mu=mu)).abs().max()
        print(f"  flow 'simple' vs the reference grid linspace(1, 0) shifted, {label}, {steps} steps: max diff {float(diff):.2e}")


def noise_section() -> None:
    print("== initial noise (ctx.noise: one CPU generator, then moved to the device)")
    shape = (4, 4, SIZE // 8, SIZE // 8)
    cpu = worker_noise.noise(torch, SEED, shape)
    gpu = worker_noise.noise(torch, SEED, shape, device=torch.device("cuda"))
    alone = worker_noise.noise(torch, SEED, (1, *shape[1:]), start_index=2, device=torch.device("cuda"))
    print(f"  batch of 4, CPU {tensor_hash(cpu)}; after the move to {gpu.device} {tensor_hash(gpu)} -> {same(tensor_hash(cpu), tensor_hash(gpu))}")
    print(f"  item 2 of the batch {tensor_hash(cpu[2:3])}; item 2 drawn alone on CUDA {tensor_hash(alone)} -> "
          f"{same(tensor_hash(cpu[2:3]), tensor_hash(alone))}")
    flux = (1, 16, SIZE // 8, SIZE // 8)
    a, b = worker_noise.noise(torch, 42, flux), worker_noise.noise(torch, 42, flux, device=torch.device("cuda"))
    print(f"  FLUX latent noise seed 42: CPU {tensor_hash(a)}, CUDA {tensor_hash(b)} -> {same(tensor_hash(a), tensor_hash(b))}")


class SdxlSection:
    def __init__(self, gate: GateRun, path: Path, label: str, cfg: float):
        self.g, self.label, self.cfg = gate, label, cfg
        self.m = SdxlModels(gate.host, path, label)
        self.pos = self.m.cond(PROMPT, width=SIZE, height=SIZE)
        self.neg = self.m.cond(NEGATIVE, width=SIZE, height=SIZE)
        self.empty = self.m.empty(SIZE, SIZE)
        self.grid_hashes: dict[tuple[str, str], Sampled] = {}

    def sample(self, sampler: str, scheduler: str, *, node: str = "Sampler", positive=None, latent=None, previews=False, **kw) -> Sampled:
        params = dict(seed=SEED, steps=STEPS, cfg=self.cfg, sampler=sampler, scheduler=scheduler) | kw
        return self.g.node(node, self.m, positive or self.pos, latent or self.empty, negative=self.neg, previews=previews, **params)

    def grid(self) -> None:
        print(f"== {self.label}: 8 samplers x 6 schedulers (seed {SEED}, {STEPS} steps, cfg {self.cfg}, {SIZE}x{SIZE})")
        rows = []
        for sampler in SAMPLERS:
            row = []
            for scheduler in SCHEDULERS:
                s = self.g.decoded(self.m, self.sample(sampler, scheduler))
                self.grid_hashes[(sampler, scheduler)] = s
                self.g.save(s.image, f"{self.label}-{sampler}-{scheduler}", side=512)
                print(f"  {sampler:15s} {scheduler:11s} latent {s.hash}  {s.run.ms / 1000:5.1f} s")
                row.append(s.image)
            rows.append(row)
        grid(rows, list(SAMPLERS), list(SCHEDULERS), cell=256, label_width=170).save(self.g.out / f"grid-{self.label}.png")
        print("  node log of the last render: " + next((line for line in s.run.logs if line.startswith("graft.node")), "-"))

    def parity(self) -> None:
        print(f"== {self.label}: node path vs the N1 gate path (SdxlDenoiser + run_sampler, same modules and settings)")
        entry = self.g.host.models.materialize(self.m.handle)
        pos = encode_sdxl(self.m.clip_l, self.m.clip_g, PROMPT)
        neg = encode_sdxl(self.m.clip_l, self.m.clip_g, NEGATIVE)
        with self.g.host.models.use(entry), torch.inference_mode():
            schedule = DiscreteSchedule(ztsnr=self.m.prediction.ztsnr)
            for sampler, scheduler in N1_PAIRS:
                den = SdxlDenoiser(entry.module, schedule, self.m.prediction, pos, neg, self.cfg, size_ids(SIZE, SIZE))
                ref = run_sampler(sampler, den, make_sigmas(schedule, scheduler, STEPS), seed=SEED,
                                  shape=(1, 4, SIZE // 8, SIZE // 8), device="cuda")
                node = self.grid_hashes[(sampler, scheduler)].hash
                print(f"  {sampler:13s} {scheduler:7s} N1 path {tensor_hash(ref)}  node {node} -> {same(tensor_hash(ref), node)}")

    def reruns(self) -> None:
        print(f"== {self.label}: cache-off re-runs (a fresh node call each, no cache in between)")
        for sampler, scheduler in (("euler", "normal"), ("dpmpp_2m", "karras"), ("uni_pc", "karras"), ("dpmpp_2m_sde", "exponential")):
            again = self.sample(sampler, scheduler)
            first = self.grid_hashes[(sampler, scheduler)].hash
            print(f"  {sampler:13s} {scheduler:11s} grid run {first}  re-run {again.hash} -> {same(first, again.hash)}")
        s = self.g.decoded(self.m, self.sample("dpmpp_2m", "karras", previews=True))
        print(f"  dpmpp_2m karras with previews on: latent {s.hash} -> {same(s.hash, self.grid_hashes[('dpmpp_2m', 'karras')].hash)} with the grid run")
        self.g.strip(s, f"{self.label}-dpmpp_2m-karras")

    def chained(self) -> None:
        half = STEPS // 2
        print(f"== {self.label}: SamplerAdvanced 0->{half} (leftover noise) + {half}->{STEPS} (no noise added) vs one Sampler")
        cells = []
        for sampler, scheduler in (("euler", "normal"), ("dpmpp_2m", "karras")):
            first = self.sample(sampler, scheduler, node="SamplerAdvanced", add_noise=True, start_step=0, end_step=half,
                                return_leftover_noise=True)
            latent = g.LatentValue(samples=first.latent, arch="sdxl")
            second = self.sample(sampler, scheduler, node="SamplerAdvanced", latent=latent, add_noise=False, start_step=half,
                                 end_step=10000, return_leftover_noise=False)
            full = self.grid_hashes[(sampler, scheduler)]
            note = "" if second.hash == full.hash else f" ({self.g.diff(second.latent, full.latent)}; 2M restarts its history at the cut)"
            print(f"  {sampler:9s} {scheduler:7s} chained {second.hash}  full {full.hash} -> {same(second.hash, full.hash)}{note}")
            cells += [self.g.decoded(self.m, first).image, self.g.decoded(self.m, second).image, full.image]
        cols = ["euler: first half (leftover)", "euler: chained", "euler: one run", "2M: first half", "2M: chained", "2M: one run"]
        grid([cells], [self.label], cols, cell=256, label_width=120).save(self.g.out / f"chained-{self.label}.png")

    def features(self) -> None:
        print(f"== {self.label}: CFG rescale, combined entries, img2img, inpaint (dpmpp_2m karras)")
        rescale = [self.g.decoded(self.m, self.sample("dpmpp_2m", "karras", cfg_rescale=phi)) for phi in (0.0, 0.5, 0.7)]
        print("  cfg_rescale 0 / 0.5 / 0.7: latents " + ", ".join(s.hash for s in rescale)
              + f"; latent std {[round(float(s.latent.std()), 3) for s in rescale]}")
        other = self.m.cond(OTHER, width=SIZE, height=SIZE)
        both = self.m.cond(PROMPT, OTHER, width=SIZE, height=SIZE)
        combined = [self.g.decoded(self.m, self.sample("dpmpp_2m", "karras", positive=c)) for c in (other, both)]
        print(f"  second prompt alone {combined[0].hash}; both prompts as two entries (averaged) {combined[1].hash}")
        base = self.grid_hashes[("dpmpp_2m", "karras")]
        img2img = self.g.decoded(self.m, self.sample("dpmpp_2m", "karras", positive=other, denoise=0.5,
                                                    latent=g.LatentValue(samples=base.latent, arch="sdxl")))
        mask = torch.zeros(1, 1, SIZE // 8, SIZE // 8)
        mask[..., SIZE // 16 :] = 1.0
        inpaint = self.g.decoded(self.m, self.sample("dpmpp_2m", "karras", positive=other,
                                                    latent=g.LatentValue(samples=base.latent, arch="sdxl", noise_mask=mask)))
        kept = (inpaint.latent.cpu() - base.latent.cpu())[..., : SIZE // 16].abs().max()
        print(f"  img2img denoise 0.5 {img2img.hash}; inpaint right half {inpaint.hash}, "
              f"max abs latent change in the unmasked left half {float(kept):.3g}")
        cells = [s.image for s in rescale] + [s.image for s in combined] + [base.image, img2img.image, inpaint.image]
        cols = ["rescale 0", "rescale 0.5", "rescale 0.7", "2nd prompt", "both entries", "base", "img2img 0.5", "inpaint right"]
        grid([cells], [self.label], cols, cell=256, label_width=120).save(self.g.out / f"features-{self.label}.png")

    def run(self) -> None:
        self.grid()
        self.parity()
        self.reruns()
        self.chained()
        self.features()
        self.m.close()


def main(argv: list[str] | None = None) -> int:
    from graft_core_dev.tools.sampling_gate_flux import dev_section, schnell_chain_section, schnell_section

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("eps", "vpred", "schnell", "dev", "clip-l", "t5", "ae"):
        ap.add_argument(f"--{name}", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="schedules,noise,sdxl,schnell,dev")
    args = ap.parse_args(argv)
    only = set(args.only.split(","))
    start = time.perf_counter()
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    if "schedules" in only:
        schedules_section()
    if "noise" in only:
        noise_section()
    gate = GateRun(args.out)
    if "sdxl" in only:
        SdxlSection(gate, args.eps, "eps", 5.5).run()
        SdxlSection(gate, args.vpred, "vpred-ztsnr", 4.5).run()
    if "schnell" in only:
        schnell_section(gate, args)
    if "schnell-chain" in only:
        schnell_chain_section(gate, args)
    if "dev" in only:
        dev_section(gate, args)
    print(f"done in {time.perf_counter() - start:.0f} s, peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
