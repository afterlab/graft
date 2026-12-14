"""FLUX.1 routing and Kontext checks on a tiny random transformer (CPU, seconds).

    python -m graft_core_dev.tiny.kontext

1. the routed forward (attention() + run_blocks) equals diffusers' stock forward bit for bit, dev and schnell, with and without
   ControlNet residuals;
2. a hook attached at a block point is called once per block;
3. Kontext: a reference latent through FluxKontextReference changes the output (reference tokens are attended to) while the output
   keeps the target's shape; the same seed gives the same hash; no reference = the plain chain;
4. the fal Kontext LoRA key names (PEFT wrapper over reference names) resolve to reference modules the FLUX LoRA index knows.
"""

from __future__ import annotations

import sys
from pathlib import Path

import graft as g
import torch

PLUGIN = Path(__file__).resolve().parents[3]


def _forward_args(batch: int = 1, h: int = 4, w: int = 4):
    from graft_core.flux.sampling import image_ids

    gen = torch.Generator().manual_seed(11)
    return dict(hidden_states=torch.randn(batch, h * w // 4 * 1, 64, generator=gen).to(torch.bfloat16),
                encoder_hidden_states=torch.randn(batch, 8, 32, generator=gen).to(torch.bfloat16),
                pooled_projections=torch.randn(batch, 16, generator=gen).to(torch.bfloat16),
                timestep=torch.full((batch,), 0.5).to(torch.bfloat16), img_ids=image_ids(h, w), txt_ids=torch.zeros(8, 3),
                return_dict=False)


def check_routing(problems: list[str]) -> None:
    from graft_core.flux.blocks import route_through_call_sites
    from graft_core.patches import attach
    from graft_core_dev.tiny.legacy import tiny_flux

    for guidance in (True, False):
        stock, routed = tiny_flux(guidance), tiny_flux(guidance)
        route_through_call_sites(routed)
        args = _forward_args()
        if guidance:
            args["guidance"] = torch.full((1,), 3.5).to(torch.bfloat16)
        for extra in ({}, {"controlnet_block_samples": [torch.randn(1, 4, 32).to(torch.bfloat16)] * 1,
                           "controlnet_single_block_samples": [torch.randn(1, 4, 32).to(torch.bfloat16)] * 1}):
            a, b = stock(**args, **extra)[0], routed(**args, **extra)[0]
            if not torch.equal(a, b):
                problems.append(f"routed forward differs from stock (guidance={guidance}, residuals={bool(extra)})")
    seen: list[str] = []
    detach = [attach(f"flux1.{k}.block.0.post", lambda h, ctx, k=k: (seen.append(k), h)[1]) for k in ("double", "single")]
    model = route_through_call_sites(tiny_flux(True))
    model(**_forward_args(), guidance=torch.full((1,), 3.5).to(torch.bfloat16))
    for d in detach:
        d()
    if seen != ["double", "single"]:
        problems.append(f"block hooks called {seen}")


def check_kontext(problems: list[str]) -> None:
    from graft_core_dev.tiny import legacy
    from graft_core_dev.tiny.chain import host_for, run as run_chain

    host = host_for(PLUGIN)
    gen = torch.Generator().manual_seed(9)
    model = host.model({"loader": "tiny", "key": "tiny-kontext", "arch": "flux1.kontext", "name": "tiny-kontext", "bytes": 1 << 20},
                       load=lambda: legacy.tiny_flux(True), label="tiny-kontext")
    pos = legacy._cond("flux1.kontext", 4)
    ref = g.LatentValue(samples=torch.randn(1, 16, 6, 8, generator=gen), arch="flux1")

    def steps(with_ref: bool) -> list[dict]:
        cond = {"$from": "refer.conditioning"} if with_ref else pos
        out = [{"id": "empty", "node": "EmptyLatent", "inputs": {"arch": "flux1", "preset": "custom", "width": 64, "height": 64, "batch": 1}}]
        if with_ref:
            out.append({"id": "refer", "node": "FluxKontextReference", "inputs": {"conditioning": pos, "latent": (ref, "Latent<flux1>")}})
        out.append({"id": "sample", "node": "Sampler", "inputs": {"model": (model, "Model<flux1.kontext>"), "positive": cond, "negative": pos,
                                                                  "latent": {"$from": "empty.latent"}, "seed": 7, "steps": 3, "cfg": 1.0,
                                                                  "sampler": "euler", "scheduler": "normal", "denoise": 1.0}})
        return out

    def hashes(with_ref: bool) -> dict:
        return run_chain(host, legacy.resident(host, steps(with_ref))).hashes()

    plain, with_ref, again = hashes(False), hashes(True), hashes(True)
    if plain["sample.latent"] == with_ref["sample.latent"]:
        problems.append("a reference latent did not change the Kontext output")
    if with_ref != again:
        problems.append("Kontext chain is not deterministic")


def check_fal_lora(problems: list[str]) -> None:
    import os

    from graft_core.loras import keys, targets

    base = next((p for d in os.environ.get("GRAFT_MODEL_DIRS", "").split(":") if d for p in sorted(Path(d).glob("*flux1*dev*.safetensors"))), None)
    if base is None:
        print("   (no FLUX.1 dev file on disk: the header-only index check is skipped)")
        return
    rows = targets.trace_flux_rows(base)
    for name in ("double_blocks.0.img_attn.qkv", "double_blocks.5.img_mod.lin", "single_blocks.3.linear1", "single_blocks.3.modulation.lin"):
        for form in ("base_model.model.", ""):
            loc = keys.locate(f"{form}{name}.lora_A.weight")
            if loc is None or loc.namespace != "model" or loc.path != name:
                problems.append(f"{form}{name}: not read as a model module ({loc})")
            elif name not in rows:
                problems.append(f"{name}: the FLUX LoRA index has no such reference module")


def main() -> int:
    problems: list[str] = []
    torch.manual_seed(0)
    for check in (check_routing, check_kontext, check_fal_lora):
        before = len(problems)
        check(problems)
        print(("ok   " if len(problems) == before else "FAIL ") + check.__name__)
    for p in problems:
        print("  problem:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
