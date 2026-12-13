"""Synthesise LoRA files from documented key layouts (no LoRA downloads; samples for the LoRA gate).

    python -m graft_core_dev.tools.make_lora flux --base <FLUX transformer> --out <dir> [--rank 16 --ratio 0.2 --seed 7]
    python -m graft_core_dev.tools.make_lora sdxl --kohya <kohya SDXL LoRA> --out <dir> [--seed 7]

flux: one seeded low-rank delta on every double block's image and text attention (qkv, proj) and every single
block's qkv rows of linear1 and linear2, written in the three FLUX layouts: kohya (fused names, `alpha = rank / 2`
with the up weights doubled so the product is unchanged), XLabs (`processor.qkv_lora1` ...) and diffusers /
ai-toolkit (`transformer.transformer_blocks.N.attn.to_q.lora_A.weight` ...). The delta of each module has an RMS of
`ratio` times that of the base weight. All scalings are powers of two, so the three files carry the same delta
exactly.

sdxl: the kohya file's adapters re-expressed exactly in other LyCORIS layouts: a LoHa with `w1 = (up / u, down / v)`
and `w2 = u v^T` (random positive u, v: the Hadamard product gives back `up @ down`), and a LoKr with `w1 = [[2]]`
and `w2 = up @ (down / 2)`. Each renders like the kohya file it came from.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from graft_core.loading.state_dict import open_state_dict, read_header
from graft_core.loras.keys import group_keys

HIDDEN, DOUBLE, SINGLE, MLP = 3072, 19, 38, 12288


def flux_modules() -> list[tuple[str, int, int, int]]:
    """(reference module, rows the delta covers, total module rows, in features)."""
    out = []
    for n in range(DOUBLE):
        for stream in ("img", "txt"):
            out.append((f"double_blocks.{n}.{stream}_attn.qkv", 3 * HIDDEN, 3 * HIDDEN, HIDDEN))
            out.append((f"double_blocks.{n}.{stream}_attn.proj", HIDDEN, HIDDEN, HIDDEN))
    for n in range(SINGLE):
        out.append((f"single_blocks.{n}.linear1", 3 * HIDDEN, 3 * HIDDEN + MLP, HIDDEN))
        out.append((f"single_blocks.{n}.linear2", HIDDEN, HIDDEN, HIDDEN + MLP))
    return out


def base_rms(path: Path, modules: list[str]) -> dict[str, float]:
    from graft_core.loading.gguf import dequantize

    if path.suffix == ".gguf":
        state = open_state_dict(path)
        return {m: float(dequantize(state[f"{m}.weight"], torch.float32).pow(2).mean().sqrt()) for m in modules}
    table, _ = read_header(path)
    names = {k.removeprefix("model.diffusion_model.").removeprefix("diffusion_model."): k for k in table}
    with safe_open(str(path), framework="pt") as f:
        return {m: float(f.get_tensor(names[f"{m}.weight"]).float().pow(2).mean().sqrt()) for m in modules}


def flux(args) -> None:
    gen = torch.Generator().manual_seed(args.seed)
    mods = flux_modules()
    rms = base_rms(Path(args.base), [m for m, *_ in mods])
    r, dt = args.rank, torch.bfloat16
    kohya, xlabs, diffusers = {}, {}, {}
    for module, rows, total, fan_in in mods:
        down = (torch.randn(r, fan_in, generator=gen) / fan_in**0.5).to(dt)
        a = args.ratio * rms[module] * fan_in**0.5
        up = (torch.randn(rows, r, generator=gen) * a / r**0.5).to(dt)
        k = "lora_unet_" + module.replace(".", "_")
        full_up = torch.cat([up, torch.zeros(total - rows, r, dtype=dt)]) if total > rows else up
        kohya |= {f"{k}.lora_down.weight": down, f"{k}.lora_up.weight": full_up * 2, f"{k}.alpha": torch.tensor(r / 2, dtype=dt)}
        block, n, part = _split(module)
        xl = _xlabs_name(block, n, part)
        xlabs |= {f"{xl}.down.weight": down, f"{xl}.up.weight": up}
        for name, lo in _diffusers_targets(block, n, part):
            diffusers |= {f"transformer.{name}.lora_A.weight": down, f"transformer.{name}.lora_B.weight": up[lo:lo + HIDDEN] if lo is not None else up}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"source": "graft synthetic", "seed": str(args.seed), "rank": str(r), "ratio": str(args.ratio)}
    for name, sd in (("flux-kohya", kohya), ("flux-xlabs", xlabs), ("flux-diffusers", diffusers)):
        save_file({k: v.clone().contiguous() for k, v in sd.items()}, str(out / f"{name}.safetensors"), metadata=meta)
        print(f"wrote {name}.safetensors: {len(sd)} tensors")


def _split(module: str) -> tuple[str, int, str]:
    block, n, part = module.split(".", 2)
    return block, int(n), part


def _xlabs_name(block: str, n: int, part: str) -> str:
    if block == "double_blocks":
        stream, kind = part.split("_attn.")
        return f"double_blocks.{n}.processor.{kind}_lora{1 if stream == 'img' else 2}"
    return f"single_blocks.{n}.processor.{'qkv_lora' if part == 'linear1' else 'proj_lora'}"


def _diffusers_targets(block: str, n: int, part: str) -> list[tuple[str, int | None]]:
    if block == "double_blocks":
        stream, kind = part.split("_attn.")
        b = f"transformer_blocks.{n}.attn"
        if kind == "qkv":
            names = ("to_q", "to_k", "to_v") if stream == "img" else ("add_q_proj", "add_k_proj", "add_v_proj")
            return [(f"{b}.{x}", i * HIDDEN) for i, x in enumerate(names)]
        return [(f"{b}.to_out.0" if stream == "img" else f"{b}.to_add_out", None)]
    b = f"single_transformer_blocks.{n}"
    if part == "linear1":
        return [(f"{b}.attn.{x}", i * HIDDEN) for i, x in enumerate(("to_q", "to_k", "to_v"))]
    return [(f"{b}.proj_out", None)]


def sdxl(args) -> None:
    src = open_state_dict(args.kohya)
    groups, strays = group_keys(src)
    if strays:
        raise SystemExit(f"{len(strays)} keys of no known scheme, e.g. {strays[:3]}")
    gen = torch.Generator().manual_seed(args.seed)
    loha, lokr = {}, {}
    for g in groups.values():
        k = {s: src[key] for s, key in g.keys.items()}
        down, up = k["lora_down.weight"].float(), k["lora_up.weight"].float()
        if down.dim() == 4 and down.shape[2:] != (1, 1):
            raise SystemExit(f"{g.path}: a kxk LoCon adapter has no exact LoHa form here; use a plain kohya file")
        down2, up2, r = down.flatten(1), up.flatten(1), down.shape[0]
        name = next(iter(g.keys.values())).split(".", 1)[0]
        u = torch.rand(up2.shape[0], generator=gen) * 1.5 + 0.5
        v = torch.rand(down2.shape[1], generator=gen) * 1.5 + 0.5
        w2a, w2b = torch.zeros(up2.shape[0], r), torch.zeros(r, down2.shape[1])
        w2a[:, 0], w2b[0] = u, v
        loha |= {f"{name}.hada_w1_a": up2 / u[:, None], f"{name}.hada_w1_b": down2 / v[None], f"{name}.hada_w2_a": w2a, f"{name}.hada_w2_b": w2b}
        lokr |= {f"{name}.lokr_w1": torch.tensor([[2.0]]), f"{name}.lokr_w2_a": up2, f"{name}.lokr_w2_b": down2 / 2}
        if "alpha" in k:
            loha[f"{name}.alpha"] = lokr[f"{name}.alpha"] = k["alpha"].float()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"source": "graft synthetic (re-expressed kohya)", "seed": str(args.seed)}
    for label, sd in (("sdxl-loha", loha), ("sdxl-lokr", lokr)):
        save_file({k: v.to(torch.float32).contiguous() for k, v in sd.items()}, str(out / f"{label}.safetensors"), metadata=meta)
        print(f"wrote {label}.safetensors: {len(sd)} tensors from {len(groups)} adapters")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("flux")
    f.add_argument("--base", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--rank", type=int, default=16)
    f.add_argument("--ratio", type=float, default=0.2)
    f.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("sdxl")
    s.add_argument("--kohya", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    flux(args) if args.cmd == "flux" else sdxl(args)


if __name__ == "__main__":
    main()
