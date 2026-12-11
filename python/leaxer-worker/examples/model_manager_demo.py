"""Model manager demo on the CPU: tier moves under a RAM budget, pin protection, memory modes on a
simulated accelerator, group offloading and OOM capture. Real torch modules and real memory-mapped
weight files; the accelerator in part 2 is only accounting (`SimulatedBackend`), because this runs
on machines without a GPU. Real GPU behaviour is shown by the FLUX package.

    python examples/model_manager_demo.py <scratch dir>
"""

import logging
import sys
import time
from pathlib import Path

import torch

import leaxer as lx
from leaxer_worker.models import ModelManager, SimulatedBackend

MIB = 1 << 20
T0 = time.monotonic()


class Stamp(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return f"[{time.monotonic() - T0:6.2f}s] {record.getMessage()}"


def table(m: ModelManager, title: str) -> None:
    s = m.state()
    rows = ", ".join(f"{e.label}:{e.tier}{'*' if e.pinned else ''}" for e in sorted(s.entries, key=lambda e: e.label))
    vram = f", accelerator free {s.vram.free // MIB} of {s.vram.total // MIB} MiB" if s.vram else ""
    print(f"    {title}: {rows}   (cpu tier {sum(e.bytes for e in s.entries if e.tier == 'cpu') // MIB} MiB{vram}; * = pinned)", flush=True)


def make_weights(folder: Path, name: str, mib: int) -> Path:
    """A module of about `mib` MiB saved as a state dict (the file a loader memory-maps)."""
    side = 1024
    layers = max(1, mib * MIB // (side * side * 4))
    module = torch.nn.Sequential(*[torch.nn.Linear(side, side, bias=False) for _ in range(layers)])
    path = folder / f"{name}.pt"
    torch.save(module.state_dict(), path)
    return path


def loader(path: Path, layers: int):
    def load():
        module = torch.nn.Sequential(*[torch.nn.Linear(1024, 1024, bias=False, device="meta") for _ in range(layers)])
        module.load_state_dict(torch.load(path, mmap=True, weights_only=True), assign=True)  # file-backed pages
        return module

    return load


def part_one(folder: Path) -> None:
    print("== 1. RAM budget of 300 MiB, models of 100 MiB each, no accelerator (everything on the CPU)")
    m = ModelManager(torch, 0, ram_budget_bytes=300 * MIB)
    m.on_change = lambda: None
    files = {n: make_weights(folder, n, 100) for n in "ABCDEF"}
    get = lambda n: m.get(n, load=loader(files[n], 25), label=n)  # noqa: E731 - 25 layers of 4 MiB
    for n in "ABC":
        get(n)
    table(m, "after loading A, B, C")
    get("D")
    table(m, "after loading D (A was least recently used)")
    print("-- use(A): A is rebuilt from its weight file and pinned; B is the least recently used and makes room")
    a = get("A")
    with m.use(a):
        table(m, "inside use(A)")
        print("-- while A is pinned, load E and F: they push C, D and each other out, never A")
        get("E")
        get("F")
        table(m, "A still pinned")
        assert a.tier == "cpu" and a.module is not None
    table(m, "after leaving use(A)")
    print("-- pin everything that is resident, then load one more: nothing can move")
    resident = [e for e in m._entries.values() if e.tier == "cpu"]
    with m.use(*resident):
        get("B")
        table(m, "all pinned, B loaded anyway")
    table(m, "after unpinning")
    print()


def part_two(folder: Path) -> None:
    print("== 2. memory modes on a simulated 2 GiB accelerator (accounting only)")
    backend = SimulatedBackend(2048 * MIB)
    m = ModelManager(torch, 0, backend=backend)
    sizes = {"unet": 700, "clip": 300, "vae": 150, "big": 1700}
    entries = {n: m.get(n, load=lambda n=n: torch.nn.Linear(8, 8), bytes_hint=s * MIB, label=n) for n, s in sizes.items()}
    unet, clip, vae, big = (entries[n] for n in ("unet", "clip", "vae", "big"))
    print("-- auto: unet + clip (1000 MiB) fit with the 512 MiB reserve for activations -> gpu: they stay resident after the call")
    m.begin_task("auto")
    with m.use(unet, clip):
        table(m, "inside")
    table(m, "after (resident for the next run)")
    print("-- auto: big (1700 MiB) is larger than the 1536 MiB usable -> sequential offload (group hooks, module stays on the cpu tier)")
    m.begin_task("auto")
    with m.use(big):
        table(m, "inside")
    table(m, "after")
    print("-- model_offload: the whole module goes to the accelerator for the call and back after it")
    m.begin_task("model_offload")
    with m.use(unet):
        table(m, "inside")
    table(m, "after")
    print("-- encoders on the CPU: device=cpu keeps the entry off the accelerator")
    m.begin_task("gpu")
    with m.use(clip, device=torch.device("cpu")):
        table(m, "inside")
    print("-- trim: free 1400 MiB of the accelerator")
    m.begin_task("gpu")
    with m.use(unet):
        pass
    with m.use(vae):
        pass
    table(m, "before trim")
    m.trim(1400 * MIB)
    table(m, "after trim(1400 MiB)")
    print("-- unload and an explicit offload to the mmap tier")
    m.offload("unet", "mmap")
    m.unload("vae")
    table(m, "after offload(unet, mmap) and unload(vae)")
    print()

    print("== 3. sequential offload: group hooks on a real 8-block module (moves are no-ops on the CPU)")
    blocks = torch.nn.Sequential(*[torch.nn.Linear(256, 256) for _ in range(8)])
    seq = m.get("seq", load=lambda: blocks, label="seq", arch="demo")
    m.begin_task("sequential_offload")
    with m.use(seq):
        out = blocks(torch.zeros(1, 256))
        table(m, "inside (stays on the cpu tier; hooks move one group at a time)")
    print(f"    hooks: {seq.hooks.describe()}; forward ran, output shape {tuple(out.shape)}")
    print()

    print("== 4. out-of-memory capture: the error carries a memory report, the accelerator is cleared for the retry")
    m.begin_task("gpu")
    try:
        with m.use(unet, clip):
            raise MemoryError("simulated allocator failure inside the node")
    except MemoryError as e:
        print("    error:", e)
        for note in e.__notes__:
            print("    note: " + note.replace("\n", "\n          "))
    table(m, "after recovery (nothing left on the accelerator)")
    print("-- the host retries with oom_retry: auto now picks the next level down (gpu -> model_offload)")
    m.begin_task("auto", escalate=True)
    with m.use(unet, clip):
        pass
    table(m, "after the retried call")
    print()

    print("== 5. a model that cannot fit at all")
    m.begin_task("gpu")
    huge = m.get("huge", load=lambda: torch.nn.Linear(8, 8), bytes_hint=4000 * MIB, label="huge")
    try:
        with m.use(huge):
            pass
    except MemoryError as e:
        print("    refused:", e)


def main(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(Stamp())
    log = logging.getLogger("leaxer.models")
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    part_one(folder)
    part_two(folder)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
