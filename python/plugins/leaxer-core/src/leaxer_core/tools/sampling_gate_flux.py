"""FLUX sections of the sampling gate (see `sampling_gate`)."""

from __future__ import annotations

import torch

import leaxer as lx
from leaxer_core.flux.sampling import FluxDenoiser, sample_flux
from leaxer_core.flux.text import FluxText
from leaxer_core.sampling.model_sampling import resolution_mu
from leaxer_core.sampling.samplers import SAMPLERS
from leaxer_core.sampling.schedulers import SCHEDULERS
from leaxer_core.tools.gate_models import FluxModels, FluxPrompts
from leaxer_core.tools.gate_runner import GateRun, Sampled, same
from leaxer_core.tools.parity.images import grid, tensor_hash

SEED, SIZE = 42, 1024
FOX = "a red fox sitting in fresh snow at dawn, soft golden light, detailed fur, photograph"
REQUIRED = (("euler", "simple"), ("euler", "beta"), ("euler", "normal"),
            ("euler_ancestral", "simple"), ("euler_ancestral", "beta"), ("euler_ancestral", "normal"))


class FluxSection:
    def __init__(self, gate: GateRun, models: FluxModels, cond: lx.ConditioningValue, steps: int):
        self.g, self.m, self.cond, self.steps = gate, models, cond, steps
        self.empty = models.empty(SIZE, SIZE)
        self.label = f"flux-{models.variant}"

    def sample(self, sampler: str, scheduler: str, *, node: str = "Sampler", latent=None, previews=False, **kw) -> Sampled:
        params = dict(seed=SEED, steps=self.steps, cfg=1.0, sampler=sampler, scheduler=scheduler) | kw
        return self.g.node(node, self.m, self.cond, latent or self.empty, previews=previews, **params)

    def gate_path(self, mu: float | None, guidance: float | None) -> str:
        """The N2 gate's own path (FluxDenoiser + sample_flux: Euler over linspace(1, 0) shifted) on the same module."""
        entry = self.g.host.models.materialize(self.m.handle)
        e = self.cond.entries[0]
        text = FluxText(e.cross_attn, e.pooled, e.cross_attn.shape[1], 0)
        with self.g.host.models.use(entry):
            den = FluxDenoiser(entry.module, text, guidance, torch.device("cuda"))
            return tensor_hash(sample_flux(den, width=SIZE, height=SIZE, steps=self.steps, seed=SEED, mu=mu))


def schnell_section(gate: GateRun, args) -> None:
    text = FluxPrompts(args.clip_l, args.t5, [FOX], lengths=(256,))
    models = FluxModels(gate.host, args.schnell, args.ae, "schnell")
    sec = FluxSection(gate, models, text.cond(FOX, "schnell"), steps=4)
    print(f"== FLUX schnell fp8: 8 samplers x 6 schedulers (seed {SEED}, 4 steps, cfg 1, T5 256, {SIZE}x{SIZE})")
    rows, runs = [], {}
    for sampler in SAMPLERS:
        row = []
        for scheduler in SCHEDULERS:
            s = gate.decoded(models, sec.sample(sampler, scheduler))
            runs[(sampler, scheduler)] = s
            gate.save(s.image, f"{sec.label}-{sampler}-{scheduler}", side=512)
            print(f"  {sampler:15s} {scheduler:11s} latent {s.hash}  {s.run.ms / 1000:5.1f} s")
            row.append(s.image)
        rows.append(row)
    grid(rows, list(SAMPLERS), list(SCHEDULERS), cell=256, label_width=170).save(gate.out / f"grid-{sec.label}.png")
    required = [[runs[pair].image for pair in REQUIRED[:3]], [runs[pair].image for pair in REQUIRED[3:]]]
    grid(required, ["euler", "euler_ancestral"], ["simple", "beta", "normal"], cell=384, label_width=170).save(
        gate.out / f"grid-{sec.label}-euler.png")
    print("  node log: " + next((line for line in s.run.logs if line.startswith("leaxer.node")), "-"))
    ref = sec.gate_path(None, None)
    node = runs[("euler", "simple")].hash
    print(f"== schnell: node euler/simple {node} vs the N2 gate path {ref} -> {same(ref, node)}")
    print("== schnell: cache-off re-runs")
    for pair in (("euler", "simple"), ("uni_pc", "beta"), ("dpmpp_2m", "normal")):
        again = sec.sample(*pair)
        print(f"  {pair[0]:9s} {pair[1]:7s} grid run {runs[pair].hash}  re-run {again.hash} -> {same(runs[pair].hash, again.hash)}")
    for pair in (("euler", "simple"), ("euler_ancestral", "beta")):
        s = gate.decoded(models, sec.sample(*pair, previews=True))
        print(f"  {pair[0]} {pair[1]} with previews on: {s.hash} -> {same(s.hash, runs[pair].hash)} with the grid run")
        gate.strip(s, f"{sec.label}-{pair[0]}-{pair[1]}")
    first = sec.sample("euler", "simple", node="SamplerAdvanced", add_noise=True, start_step=0, end_step=2, return_leftover_noise=True)
    second = sec.sample("euler", "simple", node="SamplerAdvanced", latent=lx.LatentValue(samples=first.latent, arch="flux1"),
                        add_noise=False, start_step=2, end_step=10000)
    print(f"== schnell: SamplerAdvanced 0->2 + 2->4 {second.hash} vs one run {node} -> {same(second.hash, node)}")
    models.close()


def schnell_chain_section(gate: GateRun, args) -> None:
    """SamplerAdvanced 0->2 with leftover noise, then 2->4 with no noise added, against one 4-step run, for
    euler and uni_pc (a non-zero final sigma must come back unscaled for the next sampler)."""
    text = FluxPrompts(args.clip_l, args.t5, [FOX], lengths=(256,))
    models = FluxModels(gate.host, args.schnell, args.ae, "schnell")
    sec = FluxSection(gate, models, text.cond(FOX, "schnell"), steps=4)
    print(f"== schnell: SamplerAdvanced chain 0->2 (leftover) + 2->4 vs one run (seed {SEED}, simple, {SIZE}x{SIZE})")
    rows = []
    for sampler in ("euler", "uni_pc"):
        full = gate.decoded(models, sec.sample(sampler, "simple"))
        first = gate.decoded(models, sec.sample(sampler, "simple", node="SamplerAdvanced", add_noise=True, start_step=0,
                                                end_step=2, return_leftover_noise=True))
        second = gate.decoded(models, sec.sample(sampler, "simple", node="SamplerAdvanced", add_noise=False, start_step=2,
                                                 end_step=10000, latent=lx.LatentValue(samples=first.latent, arch="flux1")))
        logs = [x for x in first.run.logs + second.run.logs if x.startswith("leaxer.node")]
        print(f"  {sampler:7s} first half std {float(first.latent.float().std()):.4f}; chained {second.hash} vs one run "
              f"{full.hash}: {gate.diff(second.latent, full.latent)}, one-run latent std {float(full.latent.float().std()):.4f}")
        for line in logs:
            print(f"    {line}")
        rows.append([first.image, second.image, full.image])
    grid(rows, ["euler", "uni_pc"], ["0->2 leftover", "chained 2->4", "one run"], cell=384, label_width=110).save(
        gate.out / "chained-flux-schnell.png")
    models.close()


def dev_section(gate: GateRun, args) -> None:
    text = FluxPrompts(args.clip_l, args.t5, [FOX], lengths=(512,))
    models = FluxModels(gate.host, args.dev, args.ae, "dev")
    sec = FluxSection(gate, models, text.cond(FOX, "dev", guidance=3.5), steps=20)
    mu = resolution_mu(SIZE, SIZE)
    print(f"== FLUX dev fp8: SetFlowShift (seed {SEED}, 20 steps, euler/simple, guidance 3.5, T5 512, {SIZE}x{SIZE})")
    plain = gate.decoded(models, sec.sample("euler", "simple"))
    line = next((x for x in plain.run.logs if x.startswith("leaxer.node")), "")
    print(f"  no SetFlowShift (descriptor default: dynamic): latent {plain.hash}; {line}")
    ref = sec.gate_path(mu, 3.5)
    print(f"  N2 gate path with mu {mu:.4f}: {ref} -> {same(ref, plain.hash)}")
    cells, labels = [plain.image], ["default (dynamic)"]
    for label, params in (("dynamic 0.5/1.15", {"mode": "dynamic"}), ("fixed mu 0.5", {"mode": "fixed", "shift": 0.5}),
                          ("fixed mu 2.0", {"mode": "fixed", "shift": 2.0})):
        shifted = gate.host.run("SetFlowShift", {"model": (models.handle, f"Model<{models.handle.arch}>"), **params}).outputs["model"]
        s = gate.decoded(models, sec.sample("euler", "simple", model=shifted))
        sampling = shifted.descriptor["sampling"]["shift"]
        line = next((x for x in s.run.logs if x.startswith("leaxer.node")), "")
        print(f"  SetFlowShift {label}: descriptor shift {sampling}, key kept {shifted.key == models.handle.key}; latent {s.hash}; {line}")
        cells.append(s.image)
        labels.append(label)
    grid([cells], ["dev"], labels, cell=384, label_width=80).save(gate.out / "flux-dev-shift.png")
    models.close()
