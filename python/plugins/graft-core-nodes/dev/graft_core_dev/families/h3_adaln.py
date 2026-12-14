"""MiniMax DiT timestep modulation checks (HX2): the pruned AdaLN rule of families/minimax_dit/adaln.py.

    python -m graft_core_dev.families.h3_adaln tiny                    # CPU: the rule on a synthetic full model
    python -m graft_core_dev.families.h3_adaln pruned FILE             # CPU: the real pruned table and block 0 / final layer
    python -m graft_core_dev.families.h3_adaln fetch DIR               # range-read the official slice (coordinator approval)
    python -m graft_core_dev.families.h3_adaln compare FILE DIR        # CPU: pruned FILE vs the full slice in DIR, 64 timesteps

tiny: a random full-layout time embedder and projection; its features silu(temb(t)) on the 1025-point grid factored
(SVD, rank 8, as a pruned export would be made) into a table and an [out, 8] projection; the module path then has to
reproduce the full modulation at off-grid timesteps (linear interpolation) and on the grid.

pruned: what the real table says about itself: shape, finite, smooth (second differences, so linear interpolation is
sound), its columns' Gram matrix, how much interpolation changes block 0's parameters between grid points, and the
module path on the real block 0 / final layer weights for 64 timesteps.

compare: the planned verification against the official full weights (time embedder, block 0 and final layer of the
FL2VA transformer the pruned GGUF was made from): max abs and relative error over 64 timesteps for t = 1 - sigma vs
the reverse direction and for interpolation vs nearest row, so the rule is settled by the numbers.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import urllib.request
from pathlib import Path

import torch

from graft_core.families.minimax_dit import adaln

problems: list[str] = []
REPO = "https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/12253298adb81e36757eabebb81d2ba1c0cc70cc/FL2VA/transformer/"
SLICE = {  # file -> tensor names (the range read; nothing else of the files is fetched)
    "model-00001-of-00013.safetensors": [*adaln.EMBED_KEYS, "blocks.0.adaln_proj.linear.weight", "blocks.0.adaln_proj.linear.bias"],
    "model-00013-of-00013.safetensors": ["final_layer.adaln_proj.linear.weight", "final_layer.adaln_proj.linear.bias"],
}
HIDDEN = 5376


def check(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    if not ok:
        problems.append(what)


def _proj(weight: torch.Tensor, bias: torch.Tensor | None) -> adaln.AdaLNProjection:
    p = adaln.AdaLNProjection(weight.shape[1], weight.shape[0])
    p.linear.weight = torch.nn.Parameter(weight, requires_grad=False)
    p.linear.bias = None if bias is None else torch.nn.Parameter(bias, requires_grad=False)
    return p


def _features(state: dict[str, torch.Tensor]) -> adaln.TimestepFeatures:
    feats = adaln.TimestepFeatures.from_state(state)
    if feats.pruned:
        feats.table.copy_(state[adaln.TABLE_KEY].to(torch.float32))
    else:
        te = feats.time_embedder
        te.proj_in.weight.data = state["time_embedder.proj_in.weight"].float()
        te.proj_in.bias.data = state["time_embedder.proj_in.bias"].float()
        te.proj_out.weight.data = state["time_embedder.proj_out.weight"].float()
        te.proj_out.bias.data = state["time_embedder.proj_out.bias"].float()
    return feats.eval()


@torch.inference_mode()
def tiny(_args) -> None:
    torch.manual_seed(0)
    hidden, width, out = 32, 48, 6 * adaln.MODALITIES * 32
    full = adaln.TimestepFeatures(pruned=False, width=width, hidden=64)
    proj = adaln.AdaLNProjection(width, out)
    grid = torch.linspace(0, 1, adaln.TABLE_POINTS)
    f = full(grid)  # [1025, 48]
    u, s, vh = torch.linalg.svd(f, full_matrices=False)
    rank = 8
    table = u[:, :rank] * s[:rank]  # [1025, 8]
    pruned = adaln.TimestepFeatures(pruned=True, width=rank)
    pruned.table.copy_(table)
    small = adaln.AdaLNProjection(rank, out)
    small.linear.weight.data = proj.linear.weight.data.float() @ vh[:rank].T
    small.linear.bias.data = proj.linear.bias.data.clone()
    energy = float((s[:rank] ** 2).sum() / (s**2).sum())
    for name, t in (("grid", grid[::64]), ("off-grid", torch.rand(64))):
        a = adaln.block_params(proj, full(t), hidden)
        b = adaln.block_params(small, pruned(t), hidden)
        err = max(float((x - y).abs().max()) for x, y in zip(a, b))
        scale = max(float(x.abs().max()) for x in a)
        check(err / scale < 2e-3 and a[0].shape == (t.numel() * 3, hidden), f"tiny {name}: rank-8 table + [out, 8] projection == full "
              f"modulation (rel err {err / scale:.2e}, SVD energy {energy:.6f}, shapes {tuple(a[0].shape)})")
    mid = (grid[:-1] + grid[1:]) / 2
    lerp = pruned(mid)
    near = table[(mid * 1024).round().long().clamp(0, 1024)]
    ref = (full(mid).float() @ vh[:rank].T)
    check(float((lerp - ref).abs().max()) < float((near - ref).abs().max()), "tiny: linear interpolation beats the nearest row between grid points")
    rows = adaln.row_index(torch.tensor([0, 0, 1]), torch.tensor([0, 1, 2]))
    check(rows.tolist() == [0, 1, 5], "row index = timestep_index * 3 + modality")
    sh, sc = adaln.final_params(adaln.AdaLNProjection(rank, 2 * hidden), pruned(torch.tensor([0.0, 1.0])))
    check(sh.shape == (2, hidden) and sc.shape == (2, hidden), "final layer: shift, scale per timestep")
    s1 = adaln.sinusoid(torch.tensor([0.0, 0.5]))
    check(s1.shape == (2, 256) and float(s1[0, :128].min()) == 1.0 and float(s1[0, 128:].abs().max()) == 0.0, "sinusoid: [cos, sin] order (flip_sin_to_cos)")


def _read(path: Path, names: list[str]) -> dict[str, torch.Tensor]:
    from graft_core.loading.state_dict import open_state_dict

    out = {}
    state = open_state_dict(path, prefixes=names)
    for k in names:
        v = state[k]
        out[k] = v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
    return out


@torch.inference_mode()
def pruned(args) -> None:
    names = [adaln.TABLE_KEY, "blocks.0.adaln_proj.linear.weight", "blocks.0.adaln_proj.linear.bias",
             "final_layer.adaln_proj.linear.weight", "final_layer.adaln_proj.linear.bias"]
    st = _read(args.file, names)
    table = st[adaln.TABLE_KEY].float()
    check(tuple(table.shape) == (adaln.TABLE_POINTS, 8) and bool(torch.isfinite(table).all()), f"table {tuple(table.shape)} {st[adaln.TABLE_KEY].dtype}, finite")
    w0 = st["blocks.0.adaln_proj.linear.weight"]
    check(tuple(w0.shape) == (6 * adaln.MODALITIES * HIDDEN, 8), f"block 0 projection {tuple(w0.shape)} {w0.dtype}")
    rng = (table.max(0).values - table.min(0).values).clamp_min(1e-12)
    d2 = (table[2:] - 2 * table[1:-1] + table[:-2]).abs().max(0).values / rng
    d1 = (table[1:] - table[:-1]).abs().max(0).values / rng
    check(float(d2.max()) < 0.05, f"table columns are smooth curves: max |2nd difference| / range {float(d2.max()):.2e} "
          f"(max step / range {float(d1.max()):.2e}); linear interpolation between rows is sound")
    gram = table.T @ table
    off = (gram - torch.diag(torch.diag(gram))).abs().max() / torch.diag(gram).max()
    norms = table.norm(dim=0)
    print(f"info table column norms {[round(float(x), 3) for x in norms]}, max off-diagonal Gram / max diagonal {float(off):.2e} "
          f"(near 0 = an SVD-style orthogonal basis), endpoints t=0 {[round(float(x), 3) for x in table[0]]}, t=1 {[round(float(x), 3) for x in table[-1]]}")
    feats = _features({adaln.TABLE_KEY: table})
    proj = _proj(w0, st["blocks.0.adaln_proj.linear.bias"])
    t = torch.linspace(0, 1, 64)
    params = adaln.block_params(proj, feats(t), HIDDEN)
    check(all(p.shape == (64 * 3, HIDDEN) and bool(torch.isfinite(p).all()) for p in params), "block 0: six [64 * 3, 5376] parameters over 64 timesteps, finite")
    gates = params[2].reshape(64, 3, HIDDEN)
    print("info block 0 |gate_msa| mean per modality at t = 0, 0.5, 1:",
          [[round(float(gates[i, m].abs().mean()), 4) for m in range(3)] for i in (0, 32, 63)])
    mid = (torch.arange(1024) + 0.5) / 1024
    lerp = proj(feats(mid))
    near = proj(table[(mid * 1024).floor().long()])
    scale = float(proj(feats(t)).abs().max())
    print(f"info interpolation vs the lower row at mid-grid points: max |diff| {float((lerp - near).abs().max()):.3g} "
          f"(max |param| {scale:.3g}, rel {float((lerp - near).abs().max()) / scale:.2e})")
    fproj = _proj(st["final_layer.adaln_proj.linear.weight"], st["final_layer.adaln_proj.linear.bias"])
    sh, sc = adaln.final_params(fproj, feats(t))
    check(sh.shape == (64, HIDDEN) and bool(torch.isfinite(sc).all()), "final layer: shift, scale [64, 5376], finite")


def _range(url: str, a: int, b: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def fetch(args) -> None:
    """Range-read the SLICE tensors (header first, then each tensor's bytes) into DIR/slice.safetensors."""
    from safetensors.torch import save_file

    dtypes = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
    out: dict[str, torch.Tensor] = {}
    for name, keys in SLICE.items():
        url = REPO + name
        n = struct.unpack("<Q", _range(url, 0, 8))[0]
        header = json.loads(_range(url, 8, 8 + n))
        for k in keys:
            h = header[k]
            a, b = h["data_offsets"]
            raw = bytearray(_range(url, 8 + n + a, 8 + n + b))
            out[k] = torch.frombuffer(raw, dtype=dtypes[h["dtype"]]).reshape(h["shape"]).clone()
            print(f"fetched {k} {h['dtype']} {h['shape']} ({(b - a) / 2**20:.1f} MiB)", flush=True)
    args.dir.mkdir(parents=True, exist_ok=True)
    save_file(out, str(args.dir / "slice.safetensors"))


@torch.inference_mode()
def compare(args) -> None:
    from safetensors.torch import load_file

    full = load_file(str(args.dir / "slice.safetensors"))
    st = _read(args.file, [adaln.TABLE_KEY, "blocks.0.adaln_proj.linear.weight", "blocks.0.adaln_proj.linear.bias",
                           "final_layer.adaln_proj.linear.weight", "final_layer.adaln_proj.linear.bias"])
    ffull = _features(full)
    fpr = _features({adaln.TABLE_KEY: st[adaln.TABLE_KEY].float()})
    table = st[adaln.TABLE_KEY].float()
    t = torch.linspace(0, 1, 64)
    report = {}
    for part, (wf, bf, wp, bp) in {
        "block0": ("blocks.0.adaln_proj.linear.weight", "blocks.0.adaln_proj.linear.bias",) * 2,
        "final": ("final_layer.adaln_proj.linear.weight", "final_layer.adaln_proj.linear.bias") * 2,
    }.items():
        pf = _proj(full[wf], full[bf])
        pp = _proj(st[wp], st[bp])
        # Reference in float32 (the rule, not bf16 rounding, is what is checked).
        ref = torch.nn.functional.linear(ffull(t), full[wf].float(), full[bf].float())
        ref_bf16 = pf(ffull(t)).float()
        scale = float(ref.abs().max())
        cases = {
            "t (1 - sigma), interpolated": pp(fpr(t)),
            "reversed (sigma), interpolated": pp(fpr(1 - t)),
            "t, nearest row": pp(table[(t * 1024).round().long()]),
        }
        report[part] = {}
        for name, got in cases.items():
            err = float((got - ref).abs().max())
            report[part][name] = {"max_abs": err, "rel": err / scale}
            print(f"info {part} {name}: max |pruned - full| {err:.4g} (rel {err / scale:.3e})")
        bf_err = float((ref_bf16 - ref).abs().max())
        print(f"info {part}: full layout at bf16 (the release's own compute) vs float32: {bf_err:.4g} (rel {bf_err / scale:.3e})")
        best = min(report[part], key=lambda k: report[part][k]["max_abs"])
        check(best == "t (1 - sigma), interpolated" and report[part][best]["rel"] < 0.02,
              f"{part}: the rule (t = 1 - sigma, row i at i/1024, linear) is the best match, rel err {report[part][best]['rel']:.3e}")
    (args.dir / "adaln_compare.json").write_text(json.dumps(report, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tiny")
    p = sub.add_parser("pruned")
    p.add_argument("file", type=Path)
    p = sub.add_parser("fetch")
    p.add_argument("dir", type=Path)
    p = sub.add_parser("compare")
    p.add_argument("file", type=Path)
    p.add_argument("dir", type=Path)
    args = parser.parse_args()
    {"tiny": tiny, "pruned": pruned, "fetch": fetch, "compare": compare}[args.cmd](args)
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
