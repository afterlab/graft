"""Peak VRAM per memory mode for the FLUX graph under emulated card sizes (section `memory` of the N6 gate).

Every scenario runs the real nodes on the in-process host with the manager planning for a smaller card
(`NodeHost.set_vram_budget`) and torch refusing to allocate past it: LoadDiffusionModel (its `memory_mode`),
LoadFluxTextEncoders, TextEncodeFlux, Sampler (4 steps, 1024x1024), VAEDecode. A scenario that does not fit fails
with the out-of-memory error, which is printed as the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

import graft_core.flux.encode as flux_encode
from graft_core_dev.tools.flux_rig import GiB, Files, Result, Rig, free_cuda, gib
from graft_core_dev.tools.nodes_gate import captioned
from graft_core_dev.tools.parity.images import tensor_hash

PROMPT = "a red fox sitting in fresh snow at dawn, soft golden light, detailed fur, photograph"


@dataclass(frozen=True)
class Scenario:
    cap: int | None  # GiB of the emulated card; None = the real one
    weights: str  # fp8 | nf4 | gguf
    mode: str
    encoders: str = "auto"  # LoadFluxTextEncoders device

    @property
    def label(self) -> str:
        cap = "24 (real)" if self.cap is None else str(self.cap)
        return f"{cap:>9} GiB  {self.weights:<5} {self.mode:<18} encoders {self.encoders}"


def scenarios() -> list[Scenario]:
    out = [Scenario(None, "fp8", "gpu")]
    for cap in (16, 12, 8):
        out += [Scenario(cap, "fp8", m) for m in ("gpu", "model_offload", "sequential_offload", "auto")]
    out += [Scenario(8, "fp8", "sequential_offload", "cpu"), Scenario(8, "fp8", "auto", "cpu")]
    out += [Scenario(8, "nf4", m) for m in ("gpu", "model_offload", "sequential_offload", "auto")]
    out += [Scenario(12, "nf4", "gpu")]
    out += [Scenario(8, "gguf", m) for m in ("model_offload", "sequential_offload", "auto")]
    return out


def park(rig: Rig) -> None:
    """Every model back to the host (hooks and tiers reset) so a scenario starts cold on the accelerator."""
    rig.host.models.unload_all()  # also keeps host RAM bounded: one scenario's weights at a time
    rig.host.release()
    free_cuda()


def available_ram_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def run_scenario(rig: Rig, files: Files, ae, sc: Scenario) -> Result:
    park(rig)
    if (free := available_ram_gib()) < 16:
        raise SystemExit(f"only {free:.1f} GiB of RAM available, FLUX needs about 16: waiting is the rule, stopping instead")
    rig.host.set_vram_budget(None if sc.cap is None else sc.cap * GiB)
    flux_encode.cache.default_cache().clear()
    res = Result()
    weights = {"fp8": (files.dev, {}), "nf4": (files.dev, {"quantize": "nf4"}), "gguf": (files.gguf, {})}[sc.weights]
    try:
        model = rig.load_model(weights[0], stages=res.stages, memory_mode=sc.mode, **weights[1])
        clip = rig.load_encoders(files, fp8=True, device=sc.encoders, stages=res.stages)
        enc = rig.encode(clip, model, PROMPT, stages=res.stages)
        res.logs += [l for l in enc.logs if "T5 length" in l]
        run = rig.sample(model, enc.outputs["conditioning"], rig.empty(1024, 1024), steps=4, stages=res.stages)
        res.latent = run.outputs["latent"]
        res.image = rig.decode(ae, res.latent, res.stages)
    except Exception as err:  # the scenario's result is the failure
        text = str(err)
        res.error = "out of memory" if "OutOfMemory" in text or "out of memory" in text or "cannot fit" in text else text.splitlines()[-1][:160]
        res.logs.append(text.splitlines()[-1][:300] if text else repr(err))
    rig.host.set_vram_budget(None)
    return res


def memory_section(rig: Rig, files: Files, ae, out: Path) -> None:
    print("== memory modes: peak VRAM (torch allocated, per stage max) for load -> encode -> 4-step sample (1024x1024) -> decode")
    print("   the manager plans for the emulated card and torch refuses allocations past it; the real card is 24 GiB with other users")
    rows, cells, labels, hashes = [], [], [], {}
    for sc in scenarios():
        res = run_scenario(rig, files, ae, sc)
        by = {s.name.split()[0]: s for s in res.stages}
        stage = lambda n: f"{by[n].peak_gib:5.2f}" if n in by else "  -  "
        seconds = sum(s.seconds for s in res.stages)
        if res.error:
            line = f"  {sc.label}  FAILED at stage {len(res.stages) + 1}: {res.error}"
        else:
            tag = tensor_hash(res.latent.samples)
            hashes.setdefault((sc.weights, sc.encoders), set()).add(tag)
            line = (f"  {sc.label}  peak {res.peak_gib:5.2f} GiB  (encode {stage('encode')}, sample {stage('sample')}, decode {stage('decode')})  "
                    f"{seconds:5.1f} s  latent {tag}")
            cells.append(res.image)
            labels.append(f"{sc.cap or 24} GiB {sc.weights} {sc.mode} enc {sc.encoders}: peak {res.peak_gib:.1f} GiB")
        print(line)
        rows.append(line)
    park(rig)
    same = {k: len(v) == 1 for k, v in hashes.items()}
    print(f"  identical latents across modes per weights/encoder placement: {same}")
    if cells:
        captioned(cells, labels, 4).save(out / "memory-modes.png")
        print("  wrote memory-modes.png")
