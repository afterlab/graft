"""FLUX gate (standalone, no SDK): every transformer weight variant rendered from the same conditioning.

    python -m graft_core_dev.tools.flux_gate --clip-l <clip_l> --t5 <t5 fp16> --t5-fp8 <t5 fp8> \
        --t5-gguf <t5 gguf> --ae <ae> --variant "dev fp8 e4m3fn=<file>" --variant "dev GGUF Q8_0=<file>" ... \
        --out <evidence dir>

Sections: (1) the flow schedule: mu per image size and the shifted dev sigmas against diffusers'
`FlowMatchEulerDiscreteScheduler`, schnell unshifted; (2) text: the T5 report (load report and encoder
outputs of the fp8 and GGUF encoders against fp16) plus CLIP-L pooled outputs; (3) every transformer
variant (the file decides dev or schnell): load report, weights held, resident VRAM, then the same
prompts and seed at three sizes with peak VRAM, seconds per step and latent hashes; dev renders with
guidance, schnell in 4 steps without; the first dev variant also renders prompt 1, and the first
schnell variant every prompt, with the fp8 and GGUF T5 conditionings at its own T5 length (latent RMS
and decoded-image difference to the fp16 T5 render printed); (4) AE decode of every latent and two grids. A variant whose weights do not fit
the free VRAM runs with block-level group offloading (printed). Run it under the GPU lock.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from graft_core.flux.ae import decode, load_flux_ae
from graft_core.flux.sampling import FluxDenoiser, flow_sigmas, image_tokens, resolution_mu, sample_flux
from graft_core.flux.text import T5_LENGTHS, FluxText, clip_pooled, load_clip_l
from graft_core.flux.transformer import load_transformer
from graft_core_dev.tools.helpers import weight_bytes
from graft_core_dev.tools.parity.images import grid, image_diff, rms, tensor_hash, to_pil
from graft_core_dev.tools.t5_report import report as t5_report

GiB = 2**30
PROMPTS = (
    ("fox", 1024, 1024, "a red fox sitting in fresh snow at dawn, soft golden light, detailed fur, photograph"),
    ("sign", 1216, 832, 'a neon sign that says "GRAFT" on a wet brick wall at night, reflections, cinematic'),
    ("nook", 832, 1216, "a cozy reading nook by a tall window, rain outside, warm lamp light, wooden shelves full of books"),
)
# Prompts (indices into PROMPTS) rendered with every T5 encoder on the first variant of each kind.
T5_PROMPTS = {"dev": (0,), "schnell": (0, 1, 2)}
T5_ENCODERS = ("fp8", "gguf")


@dataclass
class Render:
    name: str
    latent: torch.Tensor
    seconds_per_step: float
    peak_gib: float
    image: object = None


@dataclass
class T5Row:
    """One prompt on one transformer: the fp16 T5 render first, then one render per other encoder."""
    label: str
    renders: list[Render]


@dataclass
class Row:
    label: str
    variant: str
    resident_gib: float
    renders: list[Render] = field(default_factory=list)


def gib(n: int | float) -> float:
    return n / GiB


def schedule_section(steps: int, schnell_steps: int) -> None:
    from diffusers import FlowMatchEulerDiscreteScheduler

    print("== flow schedule")
    dev = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, shift=3.0)
    for name, w, h, _ in PROMPTS:
        mu = resolution_mu(w, h)
        ours = flow_sigmas(steps, mu=mu)
        dev.set_timesteps(sigmas=np.linspace(1.0, 1.0 / steps, steps), mu=mu)
        diff = (ours - dev.sigmas.float().cpu()).abs().max()
        print(f"  {name} {w}x{h}: {image_tokens(w, h)} image tokens, mu {mu:.4f}; dev sigmas "
              f"{[round(float(s), 4) for s in ours[:4]]} ... {[round(float(s), 4) for s in ours[-3:]]}; "
              f"max diff to diffusers {float(diff):.2e}")
    schnell = FlowMatchEulerDiscreteScheduler(shift=1.0)
    ours = flow_sigmas(schnell_steps, mu=None)
    schnell.set_timesteps(sigmas=np.linspace(1.0, 1.0 / schnell_steps, schnell_steps))
    diff = (ours - schnell.sigmas.float().cpu()).abs().max()
    print(f"  schnell (no shift, any size): {[round(float(s), 4) for s in ours]}; max diff to diffusers {float(diff):.2e}")


def text_section(args) -> tuple[dict, dict]:
    """`texts[(prompt, length, t5 label)] -> FluxText` for every prompt at both lengths (fp16 T5) and
    prompt 1 at the dev length with the fp8 and GGUF encoders."""
    print("== text encoders")
    jobs = [(p, n) for *_, p in PROMPTS for n in sorted(set(T5_LENGTHS.values()))]
    t5 = t5_report({"fp16": args.t5, "fp8": args.t5_fp8, "gguf": args.t5_gguf}, jobs)
    clip = load_clip_l(args.clip_l, device="cuda")
    pooled = {p: clip_pooled(clip, p) for *_, p in PROMPTS}
    print(f"  CLIP-L pooled: {', '.join(f'{name} norm {float(pooled[p].norm()):.2f}' for name, _, _, p in PROMPTS)}")
    del clip
    texts = {}
    for label in ("fp16", "fp8", "gguf"):
        for (prompt, length), (hidden, tokens) in t5.get(label, {}).items():
            texts[(prompt, length, label)] = FluxText(hidden, pooled[prompt], length, tokens)
    free()
    return texts, pooled


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def load_variant(label: str, path: Path):
    """Load on the GPU, or on the CPU with block-level group offloading when the weights do not fit."""
    from diffusers.hooks import apply_group_offloading

    free()
    free_bytes, _ = torch.cuda.mem_get_info()
    offload = path.stat().st_size + 3 * GiB > free_bytes  # weights + activations at 1024² must fit
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    model, info, report = load_transformer(path, device="cpu" if offload else "cuda")
    if offload:
        apply_group_offloading(model, onload_device=torch.device("cuda"), offload_type="block_level",
                               num_blocks_per_group=1, use_stream=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    resident = gib(torch.cuda.memory_allocated() - base)
    mode = "block-level group offload (weights do not fit the free VRAM)" if offload else "fully resident"
    print(f"== {label}: FLUX.1 {info.variant}, storage {info.storage}, file formats {info.formats}")
    print(f"    {report.summary()}")
    print(f"    weights held {gib(weight_bytes(model)):.2f} GiB, loaded in {seconds:.1f} s, {mode}; "
          f"resident VRAM {resident:.2f} GiB (free before load {gib(free_bytes):.2f} GiB)")
    return model, info, resident


def render(model, text: FluxText, *, name: str, variant: str, width: int, height: int, args) -> Render:
    steps = args.steps if variant == "dev" else args.schnell_steps
    guidance = args.guidance if variant == "dev" else None
    mu = resolution_mu(width, height) if variant == "dev" else None
    torch.cuda.reset_peak_memory_stats()
    den = FluxDenoiser(model, text, guidance, torch.device("cuda"))
    latent = sample_flux(den, width=width, height=height, steps=steps, seed=args.seed, mu=mu)
    times = den.step_times[1:] or den.step_times
    sps = float(np.mean(times))
    peak = gib(torch.cuda.max_memory_allocated())
    print(f"    {name} {width}x{height}: {steps} steps, guidance {guidance}, T5 {text.max_length} "
          f"({text.tokens} real), {sps:.3f} s/step (first step {den.step_times[0]:.2f} s), "
          f"peak VRAM {peak:.2f} GiB, latent {tensor_hash(latent)}")
    return Render(name, latent, sps, peak)


def t5_rows(model, row: Row, texts, args) -> list[T5Row]:
    """The prompts of `T5_PROMPTS` re-rendered with the fp8 and GGUF T5 conditionings at the variant's
    own T5 length; each row starts with the variant's fp16 T5 render of that prompt."""
    length = T5_LENGTHS[row.variant]
    print(f"    each T5 encoder on {row.label} (T5 {length}):")
    out = []
    for i in T5_PROMPTS[row.variant]:
        name, w, h, prompt = PROMPTS[i]
        base = row.renders[i]
        t5 = T5Row(f"{row.variant} {name}, T5 {length}", [base])
        for enc in T5_ENCODERS:
            if (prompt, length, enc) in texts:
                r = render(model, texts[(prompt, length, enc)], name=f"{name} T5 {enc}", variant=row.variant,
                           width=w, height=h, args=args)
                print(f"      latent RMS difference to T5 fp16: {rms(r.latent, base.latent):.4f}")
                t5.renders.append(r)
        out.append(t5)
    return out


def variants_section(args, texts) -> tuple[list[Row], list[T5Row]]:
    rows: list[Row] = []
    t5: list[T5Row] = []
    for label, path in args.variant:
        model, info, resident = load_variant(label, path)
        row = Row(label, info.variant, resident)
        length = T5_LENGTHS[info.variant]
        for name, w, h, prompt in PROMPTS:
            text = texts[(prompt, length, "fp16")]
            row.renders.append(render(model, text, name=name, variant=info.variant, width=w, height=h, args=args))
        if not any(r.label.startswith(info.variant + " ") for r in t5):
            t5.extend(t5_rows(model, row, texts, args))
        rows.append(row)
        del model
        free()
    return rows, t5


def decode_section(args, rows: list[Row], t5: list[T5Row]) -> None:
    print("== AE decode")
    vae, layout = load_flux_ae(args.ae, device="cuda")
    print(f"  AE: {layout.latent_channels} channels, encoder capability {layout.encoder}, "
          f"scale {vae.config.scaling_factor}, shift {vae.config.shift_factor}")
    out = Path(args.out)
    for row in rows:
        slug = row.label.replace(" ", "-")
        for r in row.renders:
            r.image = to_pil(decode(vae, r.latent)[0])
            r.image.save(out / f"{slug}-{r.name}.png")
    for t5_row in t5:
        base = t5_row.renders[0]
        for r in t5_row.renders[1:]:
            r.image = to_pil(decode(vae, r.latent)[0])
            r.image.save(out / f"{t5_row.label.split()[0]}-{r.name.replace(' ', '-')}.png")
            mad, psnr = image_diff(r.image, base.image)
            print(f"  {t5_row.label}, {r.name.split(' T5 ')[-1]} vs fp16 T5: mean abs pixel difference "
                  f"{mad:.2f} / 255, PSNR {psnr:.2f} dB")
    labels = [f"{row.label}\nresident {row.resident_gib:.1f} GiB\n"
              f"{row.renders[0].seconds_per_step:.2f} s/step at 1024x1024" for row in rows]
    sheet = grid([[r.image for r in row.renders] for row in rows], labels,
                 [f"{n} {w}x{h}" for n, w, h, _ in PROMPTS], cell=320, label_width=290)
    sheet.save(out / "grid-variants.png")
    if t5:
        cols = ["T5 fp16"] + [f"T5 {r.name.split(' T5 ')[-1]}" for r in max(t5, key=lambda x: len(x.renders)).renders[1:]]
        grid([[r.image for r in t5_row.renders] for t5_row in t5], [t5_row.label for t5_row in t5], cols,
             cell=384, label_width=260).save(out / "grid-t5.png")
    print("  wrote grid-variants.png, grid-t5.png and one PNG per render")


def parse_variant(text: str) -> tuple[str, Path]:
    label, sep, path = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError("--variant takes 'label=path'")
    return label.strip(), Path(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("--clip-l", "--t5", "--ae"):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument("--t5-fp8", type=Path)
    ap.add_argument("--t5-gguf", type=Path)
    ap.add_argument("--variant", type=parse_variant, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--schnell-steps", type=int, default=4)
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"torch {torch.__version__}, seed {args.seed}, "
          f"dev {args.steps} steps / guidance {args.guidance}, schnell {args.schnell_steps} steps")
    schedule_section(args.steps, args.schnell_steps)
    texts, _ = text_section(args)
    rows, t5 = variants_section(args, texts)
    decode_section(args, rows, t5)
    print("== summary (s/step at 1024x1024; resident = VRAM held by the weights after load)")
    for row in rows:
        r = row.renders[0]
        print(f"  {row.label:<24} {row.variant:<8} resident {row.resident_gib:6.2f} GiB  "
              f"{r.seconds_per_step:6.3f} s/step  peak {max(x.peak_gib for x in row.renders):6.2f} GiB")
    print_identical(rows)
    return 0


def print_identical(rows: list[Row]) -> None:
    """Variants whose three latents are bit-identical (same weights reached through different loaders)."""
    groups: dict[tuple[str, ...], list[str]] = {}
    for row in rows:
        groups.setdefault(tuple(tensor_hash(r.latent) for r in row.renders), []).append(row.label)
    same = [labels for labels in groups.values() if len(labels) > 1]
    print("  bit-identical latents across variants: " + ("; ".join(" = ".join(s) for s in same) or "none"))


if __name__ == "__main__":
    sys.exit(main())
