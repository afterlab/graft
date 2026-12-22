"""TaoMate-RefVSR's generator adapter on Graft's MiniMax DiT: its names, and every key mapped or a report.

The release's adapter (`adapter.safetensors`, 416 float32 tensors) names the release runtime's modules with bare lowercase
factors: `blocks.N.attn.qkv_proj.lora_a` [rank, in] and `.lora_b` [out, rank] on every block's attention `qkv_proj` /
`out_proj` and SwiGLU `mlp.fc1` / `mlp.fc2`, the same four in the two `token_refiner.blocks.N`. Those are Graft's own
module names (families/minimax_dit), so the mapping is the name itself; LoRA files reads `lora_a` / `lora_b` as
`lora_down` / `lora_up`. The fused `qkv_proj` rows are [q; k; v] as in Graft's module (the per-head interleaved reading
lost detail against the release's published tea clip: docs/families/taomate-refvsr.md). No alpha is stored: the scale is the config's lora_alpha / lora_rank (128 / 128 = 1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

TARGETS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
_KEY = re.compile(r"^((?:token_refiner\.)?blocks\.\d+)\.(" + "|".join(re.escape(t) for t in TARGETS) + r")\.lora_([ab])$")


@dataclass
class AdapterReport:
    modules: dict[str, tuple[int, int]] = field(default_factory=dict)  # module -> (out, in)
    rank: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def summary(self) -> str:
        blocks = len({m.rsplit(".", 2)[0] for m in self.modules if not m.startswith("token_refiner.")})
        refiner = len({m.rsplit(".", 2)[0] for m in self.modules if m.startswith("token_refiner.")})
        return f"{len(self.modules)} modules (rank {self.rank}) on {blocks} blocks and {refiner} refiner blocks"


def check(shapes: dict[str, tuple[int, ...]], rank: int, network: dict[str, tuple[int, ...]] | None = None) -> AdapterReport:
    """Every key named as the release names it, in a/b pairs of `rank`, on a module of the network's size (`network`: the
    weight shapes of the MiniMax DiT the adapter goes onto, by module name)."""
    rep = AdapterReport(rank=int(rank))
    pairs: dict[str, dict[str, tuple[int, ...]]] = {}
    for key, shape in sorted(shapes.items()):
        m = _KEY.match(key)
        if m is None:
            rep.problems.append(f"{key}: not a TaoMate-RefVSR adapter name (blocks.N / token_refiner.blocks.N . {' | '.join(TARGETS)} . lora_a | lora_b)")
            continue
        pairs.setdefault(f"{m.group(1)}.{m.group(2)}", {})[m.group(3)] = tuple(int(d) for d in shape)
    for module, ab in sorted(pairs.items()):
        if set(ab) != {"a", "b"}:
            rep.problems.append(f"{module}: lora_{'b' if 'a' in ab else 'a'} is missing")
            continue
        a, b = ab["a"], ab["b"]
        if len(a) != 2 or len(b) != 2 or a[0] != rank or b[1] != rank:
            rep.problems.append(f"{module}: lora_a {a} and lora_b {b} are not rank {rank} factors")
            continue
        rep.modules[module] = (b[0], a[1])
        if network is not None:
            want = network.get(f"{module}.weight")
            if want is None:
                rep.problems.append(f"{module}: the transformer has no such module")
            elif tuple(want[:2]) != (b[0], a[1]):
                rep.problems.append(f"{module}: the adapter is {b[0]}x{a[1]}, the transformer's weight {want[0]}x{want[1]}")
    if not pairs:
        rep.problems.append("no adapter tensors")
    return rep
