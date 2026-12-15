"""Weight streaming on CPU (models-plan Q2 done-check): `python -m graft_core_dev.tiny.stream_check`.

A 40-block toy (two 256x256 linears per block, a norm before and after them) is written to a safetensors
file and loaded memory-mapped, as the real loaders do. Planning sizes are scaled so every block counts as 1 GiB
(40 GiB of blocks), and the checks run on the CPU through the same code the GPU uses (`SimulatedBackend` accounting,
`onload` = cpu, data still copied file -> host slot -> device slot):

1. Plans at 2 / 6 / 24 GB: resident blocks (spread in bit-reversed order), device slots, held bytes within the budget.
2. `BlockStreamer` at each budget, synchronous and on a copy thread: output bit-identical to the plain forward over
   three calls; the host ring never takes more than one block per slot (`ring_max_fill` <= slot bytes) and has 2-3
   slots; streamed bytes are read from the file (preadv) unless a page was written; after `remove` every tensor is
   the file tensor again.
3. Patches: a weight written in place while its block is resident survives demotion and `remove` (copied back); a
   CPU tensor written in place (its pages are no longer the file's) is copied, not read from the stale file.
4. `to_device` / `to_host` (whole-module moves): unchanged file tensors are bound again, a patched one is copied.
5. `ModelManager` on a `SimulatedBackend`: auto mode streams the 40 GiB toy on 8 and 24 GiB cards with output
   identical to the plain forward, the streamed bytes count as accelerator memory, a `budget_gb` descriptor caps
   residency on a large card, an idle 9 GB encoder goes to mmap before a 13 GB model is placed (free_after_encode
   auto), `encoder_device` no longer sends large encoders to the CPU.
6. A GGUF file opens as views of its mapping (no anonymous copy of the weights).
7. The pinned cap: 64 GiB without swap, with 16 GiB disk swap, with zram only, on Windows.
8. On a CUDA card (skipped without one): a staged copy into memory that work still queued on the current stream
   writes (a buffer freed a moment ago) lands after that work, so the copy holds the source bytes.
Exits non-zero on the first failed item.
"""

from __future__ import annotations

import functools
import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

from graft_core_dev.tiny.writers import seeded, write_gguf_q8_0, write_safetensors

GIB = 1 << 30
BLOCKS = 40
DIM = 256
BLOCK_REAL = 2 * DIM * DIM * 4  # two fp32 256x256 weights (biases are small: they stay resident)
SCALE = GIB // BLOCK_REAL  # planning bytes per real byte: one block = 1 GiB
FAILED: list[str] = []


def check(ok: bool, line: str) -> None:
    print(("  OK   " if ok else "  FAIL ") + line)
    if not ok:
        FAILED.append(line)


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Linear(DIM, DIM), nn.Linear(DIM, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.b(torch.nn.functional.gelu(self.a(x)))


class Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inp = nn.LayerNorm(DIM)
        self.blocks = nn.ModuleList(Block() for _ in range(BLOCKS))
        self.out = nn.LayerNorm(DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.inp(x)
        for blk in self.blocks:
            x = blk(x)
        return self.out(x)


def shapes() -> dict[str, tuple[int, ...]]:
    out = {}
    for name, p in Toy().named_parameters():
        out[name] = tuple(p.shape)
    return out


def load(path: Path) -> Toy:
    """Built on meta, tensors assigned from the memory-mapped file (as `loading.meta.assign_weights` does)."""
    from graft_core.loading.state_dict import open_state_dict

    with torch.device("meta"):
        model = Toy()
    model.load_state_dict(open_state_dict(path), assign=True)
    return model.eval().requires_grad_(False)


def scaled(t: torch.Tensor) -> int:
    return t.numel() * t.element_size() * SCALE


def file_backed(model: nn.Module) -> bool:
    from graft_worker.models.offload import FileMap

    files = FileMap()
    return all(files.locate(p.data) is not None for p in model.parameters() if p.numel() * p.element_size() >= 64 << 10)


def plans() -> None:
    from graft_worker.models.offload import plan, spread

    print("1. plans for 40 blocks of 1 GiB (rest 0.1 GiB, scratch 0.25 GiB, depth 2)")
    check(spread(8) == [0, 4, 2, 6, 1, 5, 3, 7], f"spread(8) = {spread(8)}")
    sizes = [GIB] * BLOCKS
    for gb in (2, 6, 24):
        resident, slots = plan(sizes, GIB // 4, GIB // 10, gb * GIB, 2)
        held = GIB // 10 + GIB // 4 + len(resident) * GIB + slots * GIB
        gaps = [b - a for a, b in zip(resident, resident[1:])]
        check(held <= gb * GIB and slots >= 1 and len(resident) + slots <= gb,
              f"{gb:>2} GB: {len(resident)} resident {resident[:6]}{'...' if len(resident) > 6 else ''}, {slots} slots, "
              f"held {held / GIB:.2f} GiB, largest gap between resident blocks {max(gaps) if gaps else '-'}")
    check(plan(sizes, 0, 0, 41 * GIB, 2) == (list(range(BLOCKS)), 0), "41 GB: everything resident, no slots")


def run(model: nn.Module, x: torch.Tensor, n: int = 3) -> list[torch.Tensor]:
    with torch.inference_mode():
        return [model(x) for _ in range(n)]


def streamer_section(path: Path, ref: torch.Tensor, x: torch.Tensor) -> None:
    from graft_worker.models.offload import BlockStreamer

    print("2. BlockStreamer on the CPU at 2 / 6 / 24 GB, synchronous and threaded")
    for threaded in (False, True):
        for gb in (2, 6, 24):
            model = load(path)
            originals = {n: p.data_ptr() for n, p in model.named_parameters()}
            with torch.inference_mode():
                s = BlockStreamer(torch, model, "cpu", gb * GIB, nbytes=scaled, threaded=threaded)
            outs = run(model, x)
            same = all(torch.equal(o, ref) for o in outs)
            res = sum(b.resident for b in s.blocks)
            ring_ok = s.stats["ring_max_fill"] <= s.slot_bytes and 2 <= len(s.host) <= 3 and all(h.nbytes == s.slot_bytes for h in s.host)
            held = s.device_bytes()
            linux = sys.platform.startswith("linux")
            reads = s.stats["file_bytes"] > 0 if linux else True
            check(same and ring_ok and held <= gb * GIB and reads,
                  f"{'thread' if threaded else 'sync  '} {gb:>2} GB: identical x3 {same}; {res} resident, {len(s.dev_slots)} slots, "
                  f"held {held / GIB:.2f} GiB; ring {len(s.host)} x {s.slot_bytes // 1024} KiB, max fill {s.stats['ring_max_fill'] // 1024} KiB; "
                  f"{s.stats['uploads']} uploads ({s.stats['waited']} waited, {s.stats['prefetched']} prefetched), "
                  f"{s.stats['file_bytes'] >> 20} MiB from the file, {s.stats['copied_bytes'] >> 20} MiB copied")
            s.remove()
            back = all(p.data_ptr() == originals[n] for n, p in model.named_parameters())
            check(back and torch.equal(run(model, x, 1)[0], ref), f"{'thread' if threaded else 'sync  '} {gb:>2} GB: after remove every tensor is the file tensor again, output unchanged")


def patches_section(path: Path, x: torch.Tensor) -> None:
    from graft_worker.models.offload import BlockStreamer

    print("3. patches survive streaming")
    model = load(path)
    with torch.inference_mode():
        s = BlockStreamer(torch, model, "cpu", 6 * GIB, nbytes=scaled)
        resident = next(b for b in s.blocks if b.resident)
        target = resident.module.a.weight
        target.add_(0.01)  # a merge into the resident (device) copy
    patched_ref = run(model, x, 1)[0]
    with torch.inference_mode():
        s.replan(2 * GIB)  # the block stops being resident
    after = run(model, x, 1)[0]
    s.remove()
    final = run(model, x, 1)[0]
    check(torch.equal(after, patched_ref) and torch.equal(final, patched_ref),
          "a weight changed on the device survives demotion to streaming and remove (copied back, not rebound)")

    model = load(path)
    with torch.inference_mode():
        model.blocks[7].a.weight.add_(0.01)  # a CPU merge: those pages are no longer the file's
    plain = run(model, x, 1)[0]
    with torch.inference_mode():
        s = BlockStreamer(torch, model, "cpu", 2 * GIB, nbytes=scaled)
    streamed = run(model, x, 1)[0]
    s.remove()
    check(torch.equal(streamed, plain), f"a CPU tensor written in place streams its written values (copied {s.stats['copied_bytes'] >> 10} KiB, "
                                       f"{s.stats['file_bytes'] >> 20} MiB still read from the file)")


def moves_section(path: Path, ref: torch.Tensor, x: torch.Tensor) -> None:
    from graft_worker.models import offload

    print("4. whole-module moves")
    model = load(path)
    originals = {n: p.data_ptr() for n, p in model.named_parameters()}
    with torch.inference_mode():
        st = offload.to_device(torch, model, "cpu")
        moved = all(p.data_ptr() != originals[n] for n, p in model.named_parameters() if p.numel() * p.element_size() >= 64 << 10)
        model.blocks[3].a.weight.mul_(1.0)  # rewritten with the same bytes: still unchanged
        model.blocks[5].b.weight.mul_(1.5)  # a patch on the device copy
        back = offload.to_host(torch, model)
    rebound = [n for n, p in model.named_parameters() if p.data_ptr() == originals[n]]
    big = [n for n, p in model.named_parameters() if p.numel() * p.element_size() >= 64 << 10]
    check(moved and st["file"] > 0 and set(big) - set(rebound) == {"blocks.5.b.weight"} and back["copied"] == 4 * DIM * DIM,
          f"to_device read {st['file'] >> 20} MiB from the file ({st['copied'] >> 10} KiB copied); to_host bound "
          f"{back['rebound'] >> 20} MiB of file tensors again and copied {back['copied'] >> 10} KiB (the patched weight)")
    patched = run(model, x, 1)[0]
    check(not torch.equal(patched, ref), "the patched weight kept its new values on the CPU")


def manager_section(path: Path, ref: torch.Tensor, x: torch.Tensor) -> None:
    import graft as g
    from graft_worker.models import ModelManager, SimulatedBackend, offload

    print("5. ModelManager on a SimulatedBackend")
    total = BLOCKS * GIB + GIB // 10
    for cap in (8, 24):
        mgr = ModelManager(backend=SimulatedBackend(cap * GIB))
        mgr.group_offload_hook = functools.partial(offload.install, nbytes=scaled)
        e = mgr.get("toy", load=lambda: load(path), bytes_hint=total, label="toy")
        with torch.inference_mode():
            with mgr.use(e):
                outs = [e.module(x) for _ in range(2)]
                held = mgr._gpu_used()
        st = e.hooks
        check(all(torch.equal(o, ref) for o in outs) and 0 < held <= cap * GIB and e.tier == "cpu",
              f"{cap} GiB card, auto: identical; streamed, {sum(b.resident for b in st.blocks)} resident, "
              f"{held / GIB:.2f} GiB counted on the accelerator")
        mgr.unload_all()

    mgr = ModelManager(backend=SimulatedBackend(100 * GIB))
    mgr.group_offload_hook = functools.partial(offload.install, nbytes=scaled)

    @g.model_loader("graft_core_dev.stream_check_toy")
    def _toy(descriptor: dict) -> Toy:
        return load(path)

    handle = g.ModelHandle(descriptor={"loader": "graft_core_dev.stream_check_toy", "key": "toyb", "bytes": total, "budget_gb": 6 * GIB / 1e9},
                           key="toyb", arch="toy")
    e = mgr.materialize(handle)
    with torch.inference_mode():
        with mgr.use(e):
            out = e.module(x)
    check(torch.equal(out, ref) and e.hooks is not None and mgr._gpu_used() <= 6 * GIB,
          f"budget_gb 6.44 on a 100 GiB card: streamed within it ({mgr._gpu_used() / GIB:.2f} GiB held)")

    # free_after_encode auto and encoder_device
    mgr = ModelManager(backend=SimulatedBackend(24 * GIB))
    @g.model_loader("graft_core_dev.stream_check_fake")
    def _fake(descriptor: dict) -> nn.Module:
        return nn.Linear(4, 4)

    dit = mgr.materialize(g.ModelHandle(descriptor={"loader": "graft_core_dev.stream_check_fake", "key": "dit", "bytes": 13_000_000_000},
                                        key="dit", arch="flux1.dev"))
    enc = mgr.materialize(g.ModelHandle(descriptor={"loader": "graft_core_dev.stream_check_fake", "key": "te", "bytes": 9_000_000_000,
                                                    "device": "auto"}, key="te", arch="t5"))
    with mgr.use(enc):
        pass
    tier_after_encode = enc.tier
    with mgr.use(dit):
        pass
    check(tier_after_encode == "mmap" and dit.tier == "gpu",
          f"9 GB encoder: {tier_after_encode} after its use (a 13 GB model is known), the 13 GB model is placed whole ({dit.tier})")
    mgr = ModelManager(backend=SimulatedBackend(24 * GIB))
    enc = mgr.materialize(g.ModelHandle(descriptor={"loader": "graft_core_dev.stream_check_fake", "key": "te", "bytes": 9_000_000_000,
                                                    "device": "auto"}, key="te", arch="t5"))
    with mgr.use(enc):
        pass
    before = enc.tier
    dit = mgr.materialize(g.ModelHandle(descriptor={"loader": "graft_core_dev.stream_check_fake", "key": "dit", "bytes": 13_000_000_000},
                                        key="dit", arch="flux1.dev"))
    with mgr.use(dit):
        pass
    check(before == "gpu" and enc.tier == "mmap", f"encoder used before the model is known: {before}, then mmap when the 13 GB model is placed")

    from graft_core.loading.memory import encoder_device

    class Log:
        def info(self, *a): pass

    class Ctx:
        models = ModelManager(backend=SimulatedBackend(24 * GIB))
        log = Log()

    picks = {d: encoder_device(Ctx(), {"device": d, "bytes": 20_000_000_000}) for d in ("auto", "gpu", "stream", "cpu")}
    check(picks["auto"] is None and picks["stream"] is None and picks["gpu"] is None and str(picks["cpu"]) == "cpu",
          f"encoder_device for a 20 GB encoder on a 24 GiB card: {picks} (auto streams instead of the CPU)")
    m3 = ModelManager(backend=SimulatedBackend(24 * GIB))
    enc = m3.materialize(g.ModelHandle(descriptor={"loader": "graft_core_dev.stream_check_fake", "key": "te2", "bytes": 1000, "device": "stream"},
                                       key="te2", arch="t5"))
    with m3.use(enc):
        pass
    check(enc.policy == "sequential" and enc.hooks is not None, "device stream: the encoder always streams")


def gguf_section(tmp: Path) -> None:
    import os

    from graft_core.loading.gguf import open_gguf
    from graft_worker.models.offload import FileMap

    print("6. GGUF opens as views of its mapping")
    from diffusers.quantizers.gguf.utils import GGUFParameter  # noqa: F401 - imported before the RSS baseline

    tensors = seeded({"blk.0.ffn.weight": (4096, 8192), "blk.0.norm.weight": (8192,)}, 3)
    path = write_gguf_q8_0(tmp / "toy.gguf", tensors, arch="toy")
    del tensors
    open_gguf(path)  # first read: the reader's own setup is not counted

    def anon() -> int:
        with open(f"/proc/{os.getpid()}/status") as f:
            return next(int(l.split()[1]) for l in f if l.startswith("RssAnon:")) * 1024

    before = anon() if sys.platform.startswith("linux") else 0
    state = open_gguf(path)
    q = state["blk.0.ffn.weight"]
    mapped = FileMap().locate(q.data) is not None if sys.platform.startswith("linux") else True
    with torch.inference_mode(), torch._C.DisableTorchFunctionSubclass():
        q[0, 0].add_(0)  # copy-on-write: writable, the file is untouched
    grew = (anon() - before) if sys.platform.startswith("linux") else 0
    check(mapped and q.dtype == torch.uint8 and grew < q.numel() // 2,
          f"Q8_0 tensor {tuple(q.shape)} is a file view ({mapped}), anonymous RSS grew {grew >> 10} KiB for {q.numel() >> 10} KiB of weights")


def pinned_section() -> None:
    from graft_worker.models.offload import disk_swap_bytes, pinned_cap

    print("7. pinned cap")
    swaps = "Filename\tType\tSize\tUsed\tPriority\n/dev/zram0 partition 8388604 0 100\n/swapfile file 16777216 0 -2\n"
    zram = "Filename\tType\tSize\tUsed\tPriority\n/dev/zram0 partition 8388604 0 100\n"
    ram = 64 * GIB
    rows = {"no swap": pinned_cap(ram, 0), "zram only": pinned_cap(ram, disk_swap_bytes(zram)),
            "16 GiB swap file + zram": pinned_cap(ram, disk_swap_bytes(swaps)), "windows": pinned_cap(ram, 0, windows=True)}
    check(rows["no swap"] == rows["zram only"] == int(ram * 0.9) - 16 * GIB and rows["16 GiB swap file + zram"] == int(ram * 0.9)
          and rows["windows"] < rows["no swap"] and disk_swap_bytes(swaps) == 16 * GIB,
          "64 GiB RAM: " + ", ".join(f"{k} {v / GIB:.1f} GiB" for k, v in rows.items()) + f"; this machine: {disk_swap_bytes() >> 20} MiB disk swap")


def cuda_section() -> None:
    from graft_worker.models.offload import FileMap, _Source, staged_copy

    print("8. staged copy after queued work (CUDA)")
    if not torch.cuda.is_available():
        print("  skip  no CUDA device")
        return
    dev = torch.device("cuda")
    n = 8 << 20
    src = torch.arange(n // 4, dtype=torch.int32).view(torch.uint8)  # bytes a fill never makes
    files = FileMap()
    ok = []
    for _ in range(3):  # the first call also sets the staging ring up
        torch.cuda.synchronize()
        old = torch.empty(n, dtype=torch.uint8, device=dev)
        torch.cuda._sleep(200_000_000)  # keeps the current stream busy (a few tenths of a second)
        old.fill_(255)  # queued behind the sleep, on memory freed right after
        del old
        out = torch.empty(n, dtype=torch.uint8, device=dev)  # the caching allocator hands the same block out again
        staged_copy(torch, files, [(_Source(src, files), out)])
        torch.cuda.synchronize()
        ok.append(torch.equal(out.cpu(), src))
    check(all(ok), f"the copy lands after the current stream's queued writes to its memory ({sum(ok)} of 3)")


def main() -> int:
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory(prefix="graft-stream-") as d:
        tmp = Path(d)
        path = write_safetensors(tmp / "toy.safetensors", seeded(shapes(), 7))
        x = torch.randn(4, DIM, generator=torch.Generator().manual_seed(1))
        model = load(path)
        check(file_backed(model), "the toy's weights are memory-mapped views of its file")
        ref = run(model, x, 1)[0]
        del model
        plans()
        streamer_section(path, ref, x)
        patches_section(path, x)
        moves_section(path, ref, x)
        manager_section(path, ref, x)
        gguf_section(tmp)
        pinned_section()
        cuda_section()
    print(f"stream check: {'OK' if not FAILED else f'{len(FAILED)} FAILED'}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
