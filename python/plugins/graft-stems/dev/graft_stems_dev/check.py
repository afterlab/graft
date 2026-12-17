"""CPU checks for the stems pack, no real weights needed.

    python -m graft_stems_dev.check

Tiny random-weight RoFormers (both architectures) and a tiny Demucs: shapes, finite output, determinism, checkpoint layout detection
through a written file, the chunked overlap-add, the safe Demucs unpickler (an allowed class loads, another global is refused),
the Demucs segment/shift/bag procedure. With --roformer FILE and/or --demucs FILE: dry load of a real checkpoint (layout detected,
no missing or unexpected tensors) and one forward over a short noise clip."""

from __future__ import annotations

import argparse
import sys
import tempfile
import types
from pathlib import Path

import torch

from graft_stems import audio as au
from graft_stems.demucs import apply, states
from graft_stems.demucs.htdemucs import HTDemucs
from graft_stems.roformer import load
from graft_stems.roformer import model as rm


def check(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        raise SystemExit(1)


def tiny_cfg(arch: str) -> rm.Config:
    return rm.Config(arch=arch, dim=32, depth=2, heads=2, dim_head=64, time_depth=1, freq_depth=1, ff_mult=2, mask_hidden_layers=1,
                     mlp_expansion=2, gated=(arch == "mel_band_roformer"), norm_output=(arch == "mel_band_roformer"),
                     final_norm=(arch == "bs_roformer"), num_bands=60, n_fft=2048, hop_length=441, win_length=2048)


def roformers() -> None:
    bank = rm.mel_filter_bank(44100, 2048, 60)
    check(tuple(bank.shape) == (60, 1025) and bool((bank >= 0).all()) and bool((bank.sum(1) > 0).all()), "mel filter bank 60 x 1025, every band non-empty")
    for arch in ("bs_roformer", "mel_band_roformer"):
        torch.manual_seed(0)
        cfg = tiny_cfg(arch)
        net = rm.Roformer(cfg).eval()
        x = torch.randn(1, 2, 8820)
        with torch.no_grad():
            a, b = net(x), net(x)
        check(a.shape == x.shape and bool(torch.isfinite(a).all()) and torch.equal(a, b), f"{arch}: tiny forward {tuple(a.shape)}, finite, deterministic")
        state = {k: v for k, v in net.state_dict().items()}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / f"{arch}.safetensors"
            from safetensors.torch import save_file

            save_file({k: v.contiguous() for k, v in state.items() if not k.endswith("rotary_embed.freqs")}, str(path))
            net2, meta = load.build(path)
        got = meta["cfg"]
        same = all(getattr(got, f) == getattr(cfg, f) for f in ("arch", "dim", "depth", "heads", "gated", "norm_output", "final_norm",
                                                              "mask_hidden_layers", "mlp_expansion", "stereo", "ff_mult"))
        check(same, f"{arch}: layout read back from tensor names and shapes (rotary tables absent from the file)")
        with torch.no_grad():
            check(torch.equal(net2(x), a), f"{arch}: loaded network matches the original")


def chunking() -> None:
    mix = torch.randn(2, 44100 * 5)
    out = au.demix(lambda x: x, mix, chunk=44100, overlap=2, device="cpu", cancel=lambda: None)
    check(out.shape == mix.shape and torch.allclose(out, mix, atol=1e-5), "chunked overlap-add of an identity model returns the input")
    short = torch.randn(2, 30000)
    out = au.demix(lambda x: x * 0.5, short, chunk=44100, overlap=2, device="cpu", cancel=lambda: None)
    check(out.shape == short.shape and torch.allclose(out, short * 0.5, atol=1e-5), "a clip shorter than a chunk")


def tiny_demucs() -> HTDemucs:
    torch.manual_seed(0)
    return HTDemucs(["drums", "bass", "other", "vocals"], audio_channels=2, channels=8, growth=2, nfft=512, depth=3, kernel_size=8,
                    stride=4, time_stride=2, context=1, context_enc=0, freq_emb=0.2, emb_scale=10, emb_smooth=True, dconv_mode=3,
                    dconv_depth=1, dconv_comp=8, dconv_init=1e-3, bottom_channels=0, t_layers=2, t_heads=2, t_hidden_scale=2.0,
                    t_dropout=0.0, t_norm_first=True, segment=1.0, samplerate=8000, cac=True)


def demucs() -> None:
    model = tiny_demucs().eval()
    x = torch.randn(1, 2, 8000)
    with torch.no_grad():
        y = model(x)
    check(y.shape == (1, 4, 2, 8000) and bool(torch.isfinite(y).all()), f"tiny htdemucs forward {tuple(y.shape)}")
    # a checkpoint pickled under the upstream class path loads through the allow list
    fake = types.ModuleType("demucs.htdemucs")
    fake.HTDemucs = HTDemucs
    sys.modules["demucs"] = types.ModuleType("demucs")
    sys.modules["demucs.htdemucs"] = fake
    old = HTDemucs.__module__
    HTDemucs.__module__ = "demucs.htdemucs"
    try:
        args, kwargs = model._init_args_kwargs
        import numpy as np

        # the released htdemucs and htdemucs_ft files hold NumPy scalars (stored through _codecs.encode in protocol 2)
        pkg = {"klass": HTDemucs, "args": args, "kwargs": kwargs, "state": model.state_dict(),
               "training_args": {"lr": np.float64(3e-4), "seed": np.int64(42)}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "f7e0c4bc-aaaaaaaa.th"
            torch.save(pkg, path)
            sys.modules.pop("demucs.htdemucs"), sys.modules.pop("demucs")  # the upstream package is not importable when loading
            HTDemucs.__module__ = old
            loaded = states.build_model(states.load_package(path))
            bad = Path(d) / "bad.th"
            import os

            class Evil:
                def __reduce__(self):
                    return (os.system, ("true",))

            torch.save({"klass": Evil()}, bad)
            try:
                states.load_package(bad)
            except states.UnsafeCheckpoint:
                check(True, "safe loader: an unexpected global (os.system) is refused")
            else:
                check(False, "safe loader accepted os.system")
            import codecs

            class Rot13:
                def __reduce__(self):
                    return (codecs.encode, ("abc", "rot13"))

            torch.save({"klass": Rot13()}, bad)
            try:
                states.load_package(bad)
            except states.UnsafeCheckpoint:
                check(True, "safe loader: _codecs.encode only decodes latin1 bytes")
            else:
                check(False, "safe loader ran _codecs.encode with another codec")
    finally:
        HTDemucs.__module__ = old
    with torch.no_grad():
        check(torch.equal(loaded(x), y), "safe loader: weights and arguments round trip (NumPy scalars in the package)")
    dev = torch.device("cpu")
    mix = torch.randn(1, 2, 8000 * 3)
    a = apply.apply_model([loaded], None, mix, shifts=1, seed=1, device=dev, cancel=lambda: None)
    b = apply.apply_model([loaded], None, mix, shifts=1, seed=1, device=dev, cancel=lambda: None)
    c = apply.apply_model([loaded], None, mix[..., :6000], shifts=0, split=False, device=dev, cancel=lambda: None)
    check(a.shape == (1, 4, 2, 24000) and torch.equal(a, b) and bool(torch.isfinite(c).all()), "segments + shifts: shape, seeded determinism")
    bag = apply.apply_model([loaded] * 4, [[int(i == j) for j in range(4)] for i in range(4)], mix, shifts=0, device=dev, cancel=lambda: None)
    check(bag.shape == (1, 4, 2, 24000) and bool(torch.isfinite(bag).all()), "bag with per-source weights runs")


def real_roformer(path: Path) -> None:
    net, meta = load.build(path)
    cfg = meta["cfg"]
    check(True, f"{path.name}: {cfg.arch} dim {cfg.dim} depth {cfg.depth} heads {cfg.heads} stereo {cfg.stereo}, no missing or unexpected tensors")
    y = net(torch.randn(1, 2, 44100))
    check(bool(torch.isfinite(y).all()), "real forward over 1 s of noise is finite")


def real_demucs(path: Path) -> None:
    files, weights = __import__("graft_stems.nodes", fromlist=["x"])._demucs_files(path)
    models = __import__("graft_stems.nodes", fromlist=["x"])._load_demucs(files)
    check(True, f"{path.name}: {len(models)} model(s), sources {list(models[0].sources)}")
    y = apply.apply_model(list(models), weights, torch.randn(1, 2, 44100 * 2), shifts=0, device=torch.device("cpu"), cancel=lambda: None)
    check(bool(torch.isfinite(y).all()), "real forward over 2 s of noise is finite")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roformer", type=Path)
    ap.add_argument("--demucs", type=Path)
    args = ap.parse_args()
    roformers()
    chunking()
    demucs()
    if args.roformer:
        real_roformer(args.roformer)
    if args.demucs:
        real_demucs(args.demucs)


if __name__ == "__main__":
    main()
