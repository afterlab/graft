"""Weight streaming on the GPU (models-plan Q2 done-check, run by the a3 batch, class M):

    python -m graft_core_dev.tiny.stream_gpu_proof --dit <FLUX.1 dev fp8> --gguf <FLUX.1 dev Q8_0> \
        --clip-l <CLIP-L> --t5 <T5-XXL> --ae <FLUX autoencoder> --out <dir> [--budget-gib 6] [--steps 20] [--size 1024]

For each transformer file the FLUX graph (LoadDiffusionModel, LoadFluxTextEncoders, TextEncodeFlux, Sampler, VAEDecode)
runs node by node on the in-process host twice with the same seed: resident (memory mode gpu, the real card) and
streamed (sequential_offload with the card emulated at `--budget-gib`: torch refuses allocations past it, so the
streamer's partial residency has to fit). Per run it prints the load time of the transformer (into the cpu tier),
s/step, peak VRAM, anonymous RSS after the encoders ran and after the transformer was placed (the TE -> DiT switch),
the peak anonymous RSS of the whole run (/proc/self/status, sampled every 50 ms) and the streaming plan the manager
logged. Pass: streamed image vs resident PSNR >= 40 dB and peak anonymous RSS under 12 GB for every file; the last
line is "stream GPU proof: OK". The pictures are written to `--out`.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

PROMPT = "a red fox sitting in fresh snow at dawn, soft golden light, detailed fur, photograph"
GB = 1e9


def anon_rss() -> int:
    with open(f"/proc/{os.getpid()}/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("RssAnon:")) * 1024


class Peak:
    """The largest anonymous RSS seen while running (a sampling thread)."""

    def __init__(self) -> None:
        self.peak = anon_rss()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(0.05):
            self.peak = max(self.peak, anon_rss())

    def stop(self) -> int:
        self._stop.set()
        self._thread.join()
        return max(self.peak, anon_rss())


class Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "stream" in msg or "free_after_encode" in msg:
            self.lines.append(msg)


def psnr(a, b) -> float:
    x, y = np.asarray(a.convert("RGB"), dtype=np.float64), np.asarray(b.convert("RGB"), dtype=np.float64)
    mse = float(((x - y) ** 2).mean())
    return math.inf if mse == 0 else 10 * math.log10(255.0**2 / mse)


def one(rig, files, path: Path, budget: int | None, steps: int, size: int, log: Lines):
    from graft_core_dev.tools.flux_memory import park

    park(rig)
    rig.host.set_vram_budget(budget)
    torch.cuda.reset_peak_memory_stats()
    log.lines.clear()
    peak = Peak()
    stages: list = []
    model = rig.load_model(path, memory_mode="sequential_offload" if budget else "gpu", stages=stages)
    t0 = time.perf_counter()
    rig.host.models.materialize(model)
    load_s = time.perf_counter() - t0
    clip = rig.load_encoders(files, stages=stages)
    enc = rig.encode(clip, model, PROMPT, stages=stages)
    after_te = anon_rss()
    run = rig.sample(model, enc.outputs["conditioning"], rig.empty(size, size), steps=steps, stages=stages)
    after_dit = anon_rss()
    image = rig.decode(rig.ae, run.outputs["latent"], stages)
    peak_anon = peak.stop()
    sample = next(s for s in stages if s.name.startswith("sample"))
    rig.host.set_vram_budget(None)
    return image, {"load_s": load_s, "s_per_step": sample.seconds / steps, "peak_vram_gib": max(s.peak_gib for s in stages),
                   "anon_after_te": after_te, "anon_after_dit": after_dit, "peak_anon": peak_anon, "plan": list(log.lines)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("--dit", "--gguf", "--clip-l", "--t5", "--ae", "--out"):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument("--budget-gib", type=float, default=6.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--size", type=int, default=1024)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        print("stream GPU proof: needs CUDA")
        return 2
    from graft_core_dev.tools.flux_rig import Files, Rig

    args.out.mkdir(parents=True, exist_ok=True)
    rig = Rig()
    files = Files(clip_l=args.clip_l, t5=args.t5, t5_fp8=args.t5, ae=args.ae, dev=args.dit, schnell=args.dit, gguf=args.gguf)
    rig.ae = rig.load_ae(files)
    lines = Lines()
    logging.getLogger("graft.models").addHandler(lines)
    logging.getLogger("graft.models").setLevel(logging.INFO)
    budget = int(args.budget_gib * 2**30)
    ok = True
    for label, path in (("fp8", args.dit), ("q8_0", args.gguf)):
        resident, r = one(rig, files, path, None, args.steps, args.size, lines)
        streamed, s = one(rig, files, path, budget, args.steps, args.size, lines)
        resident.save(args.out / f"{label}-resident.png")
        streamed.save(args.out / f"{label}-streamed-{args.budget_gib:g}gib.png")
        db = psnr(resident, streamed)
        good = db >= 40 and r["peak_anon"] < 12 * GB and s["peak_anon"] < 12 * GB
        ok &= good
        for name, m in (("resident", r), (f"streamed {args.budget_gib:g} GiB", s)):
            print(f"{label} {name}: load {m['load_s']:.1f} s, {m['s_per_step']:.2f} s/step, peak VRAM {m['peak_vram_gib']:.2f} GiB, "
                  f"anon RSS after TE {m['anon_after_te'] / GB:.2f} GB, after DiT {m['anon_after_dit'] / GB:.2f} GB, peak {m['peak_anon'] / GB:.2f} GB")
            for line in m["plan"][-4:]:
                print(f"    {line}")
        print(f"{label}: PSNR streamed vs resident {db:.2f} dB -> {'OK' if good else 'FAIL'}")
    print(f"stream GPU proof: {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
