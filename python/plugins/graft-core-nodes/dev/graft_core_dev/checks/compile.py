"""Cross-family check of regional compile (X5), on the CPU with torch's dynamo front end ("eager" and "aot_eager" backends, so no
C++ compiler is needed): a toy network of repeated blocks that calls the shared attention call site and a rope helper compiles
once per class and equals the eager network; an attached forward hook (the streamer's way in) still fires; the swap is undone on
exit; quantised linears get their route before the first trace, so two runs share one graph; a forced compile failure falls
back to eager with identical output; mode off touches nothing; each family's tiny chains
run again under `blocks` and equal the plain run. The sage and flash custom ops are checked through their fake implementations
and a traced call that decides on sage under fake sm_89 capabilities.
"""

from __future__ import annotations

import torch
from torch._dynamo.utils import guard_failures
from graft_core.components import attention as A
from graft_core.components.quant import QuantLinear, build_weight
from graft_core.components.quant.formats import WEIGHT_CLASSES
from graft_core.components.quant.formats import int8 as I8
from graft_core.components.quant.spec import QuantSpec
from graft_core.sampling.ext import compile as C
from graft_core.sampling.ext.compile import regional as R
from graft_core_dev.tiny import chain
from torch import nn

CPU = torch.device("cpu")  # every network here computes on the CPU, a card in the machine or not: using() is told so, as by the sampler


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.qkv = nn.Linear(16, 48)
        self.out = nn.Linear(16, 16)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        q, k, v = (t.view(1, n, 2, 8).transpose(1, 2) for t in self.qkv(self.norm(x)).chunk(3, -1))
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        return x + self.out(A.attention(q, k, v).transpose(1, 2).reshape(1, n, 16))


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inp = nn.Linear(16, 16)
        self.blocks = nn.ModuleList(Block() for _ in range(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        cos, sin = torch.cos(torch.arange(n)[None, None, :, None] * 0.1).expand(1, 1, n, 4), torch.sin(torch.arange(n)[None, None, :, None] * 0.1).expand(1, 1, n, 4)
        h = self.inp(x).clone()  # a fresh tensor: a view as the first block's input would add a guard variant of its own
        for b in self.blocks:
            h = b(h, cos, sin)
        return h


class Counter:
    """A dynamo backend that counts the graphs it compiles."""

    def __init__(self, inner: str = "eager") -> None:
        self.n, self.inner = 0, inner

    def __call__(self, gm, example):
        self.n += 1
        if self.inner == "aot_eager":
            from torch._dynamo.backends.common import aot_autograd
            from functorch.compile import nop

            return aot_autograd(fw_compiler=nop)(gm, example)
        return gm.forward


def _net() -> Net:
    torch.manual_seed(0)
    return Net().eval()


def toy_problems() -> list[str]:
    problems: list[str] = []
    x = torch.randn(1, 12, 16, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        net = _net()
        ref = net(x)
        if [type(b).__name__ for b in C.blocks_of(net)] != ["Block"] * 4:
            problems.append("blocks_of did not pick the four repeated blocks")
        for inner in ("eager", "aot_eager"):
            backend = Counter(inner)
            hooked: list[int] = []
            for i, b in enumerate(net.blocks):
                b.register_forward_pre_hook(lambda _m, _a, i=i: hooked.append(i))
            with C.override("blocks", backend=backend):
                with C.using(net, None, CPU):
                    if not all("forward" in b.__dict__ for b in net.blocks):
                        problems.append("blocks were not swapped in")
                    first = net(x)
                    after_first = backend.n
                    again = net(torch.randn(1, 12, 16))
                    longer = net(torch.randn(1, 20, 16))  # a new token count must not recompile (dynamic shapes)
                    flat = net(x)
            if any("forward" in b.__dict__ for b in net.blocks):
                problems.append(f"{inner}: the swap was not undone on exit")
            # one graph serves the four blocks and every token count; aot_eager restarts the first trace once, so it may count two
            if backend.n != after_first or not 1 <= backend.n <= (1 if inner == "eager" else 2):
                problems.append(f"{inner}: compiled graphs {after_first} after the first call and {backend.n} at the end (four blocks, three shapes)")
            if hooked != [0, 1, 2, 3] * 4:
                problems.append(f"{inner}: forward pre-hooks did not fire once per block per call ({hooked[:8]}...)")
            if not torch.allclose(first, ref, atol=1e-5) or not torch.equal(flat, first):
                problems.append(f"{inner}: compiled output differs from eager or between two identical calls")
            del again, longer
            net = _net()
    return problems


class QBlock(nn.Module):
    """A block around an int8 convrot linear: its route and its rotation are cached per device on first use."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        torch.manual_seed(seed)
        tensors = WEIGHT_CLASSES["int8_convrot"].quantize(torch.randn(64, 64) * 0.1, convrot=16)
        weight = build_weight(QuantSpec("int8_convrot", convrot=16), tensors)
        self.lin = QuantLinear(64, 64, False, weight, torch.float32, device="cpu")
        self.norm = nn.LayerNorm(64)  # quantised buffers are not parameters: this makes the block a compile target

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.lin(self.norm(x))


class QNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(QBlock(i) for i in range(3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x)
        return x


def quant_route_problems() -> list[str]:
    """Quantised linears decide their route once per device and cache it. Decided inside the first trace, that cache was a
    guard that the next call failed: a second graph, and on the GPU a different picture for the same seed on a worker's
    first run. `using()` settles the routes first: one graph for every call, also across two runs."""
    problems: list[str] = []
    x = torch.randn(1, 6, 64, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        net = QNet().eval()
        I8._hadamards.clear()  # quantising filled it; a worker that loaded the file has no rotation for the device yet
        backend = Counter("eager")
        outs, first = [], None
        seen = {code: len(reasons) for code, reasons in guard_failures.items()}
        with C.override("blocks", backend=backend):
            for _ in range(2):  # two runs of one worker
                with C.using(net, None, CPU):
                    if not all(torch.device("cpu") in b.lin._routes for b in net.blocks):
                        problems.append("using() did not settle the quantised linears' routes before the first call")
                    outs.append(net(x))
                    first = backend.n if first is None else first
                    outs.append(net(x))
        if backend.n != first:
            problems.append(f"quantised blocks: {first} graph(s) after the first call, {backend.n} after two runs (a route decided in a trace recompiles)")
        failed = [str(r).splitlines()[0][:160] for code, reasons in guard_failures.items() for r in reasons[seen.get(code, 0):]
                  if "dict_contains" in str(r)]
        if failed:
            problems.append(f"quantised blocks: a cache filled inside a trace failed its guard ({failed[0]})")
        if not all(torch.equal(o, outs[0]) for o in outs):
            problems.append("quantised blocks: the calls of two runs differ")
    return problems


def off_and_fallback_problems() -> list[str]:
    problems: list[str] = []
    x = torch.randn(1, 12, 16, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        net = _net()
        ref = net(x)
        with C.override("off"):
            with C.using(net, None, CPU):
                if any("forward" in b.__dict__ for b in net.blocks) or not torch.equal(net(x), ref):
                    problems.append("mode off changed the network")
        with C.using(net, {"compile": "off"}, CPU):
            if any("forward" in b.__dict__ for b in net.blocks):
                problems.append("a descriptor with mode off swapped blocks")

        def broken(gm, example):
            raise RuntimeError("forced compile failure")

        R._failed.clear()
        with C.override("blocks", backend=broken):
            with C.using(net, None, CPU):
                out = net(x)
                out2 = net(x)
        if not torch.equal(out, ref) or not torch.equal(out2, ref):
            problems.append("a forced compile failure did not fall back to identical eager output")
        if not any(cls is Block for cls in R._failed):
            problems.append("the failed class was not remembered")
        R._failed.clear()
        # the descriptor key wins over the setting; a string and a dict both parse
        for key, want in (("blocks", ("blocks", True)), ({"mode": "blocks", "dynamic": False}, ("blocks", False)), ("full", ("blocks", True)),
                          ("nonsense", ("off", True))):
            spec = C.choice_for({"compile": key})
            if (spec.mode, spec.dynamic) != want:
                problems.append(f"descriptor compile={key!r} parsed as {spec.mode}/{spec.dynamic}, expected {want}")
        if C.blocks_of(nn.Sequential(nn.Linear(2, 2), nn.ReLU())):
            problems.append("a stack without a repeated block class was compiled")
    return problems


def op_problems() -> list[str]:
    """The sage and flash ops have fake implementations, and a trace that decides on sage (fake sm_89) takes the op path."""
    problems: list[str] = []
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        q = torch.empty(1, 4, 9, 64, dtype=torch.bfloat16)
        for name in ("sage_attn", "flash_attn"):
            out = getattr(torch.ops.graft, name)(q, q, q, False, None)
            if out.shape != q.shape or out.dtype != q.dtype:
                problems.append(f"{name} fake output is {tuple(out.shape)} {out.dtype}")
    saved = (A._run_sage, A._caps.get("cpu"), A.choice_for)
    calls: list[str] = []
    try:
        A._run_sage = lambda q, k, v, causal, scale: (calls.append("sage"), torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale))[1]
        A._caps["cpu"] = A.Caps(device="cuda", capability=(8, 9), sage=True, flash=True, triton=True)  # pretend: the dispatcher sees sm_89
        q, k, v = (torch.randn(1, 2, 16, 64, dtype=torch.bfloat16) for _ in range(3))
        with A.using("sage"):
            eager = A.attention(q, k, v)
            fn = torch.compile(lambda a, b, c: A.attention(a, b, c), backend=Counter("aot_eager"), fullgraph=True, dynamic=True)
            traced = fn(q, k, v)
        if calls != ["sage", "sage"]:
            problems.append(f"the sage op did not run in both the eager and the traced call: {calls}")
        if not torch.allclose(eager.float(), traced.float(), atol=1e-2):
            problems.append("traced sage call differs from the eager one")
    except Exception as err:  # noqa: BLE001
        problems.append(f"traced attention with the sage op failed: {type(err).__name__}: {str(err)[:300]}")
    finally:
        A._run_sage = saved[0]
        if saved[1] is None:
            A._caps.pop("cpu", None)
        else:
            A._caps["cpu"] = saved[1]
    return problems


def _arrays(run) -> dict[str, torch.Tensor]:
    return {key: t for key, o in run.outputs.items() for _, t in chain._tensors(o.value) if t.is_floating_point()}


def run(family, ctx) -> list[str]:
    problems = toy_problems() + quant_route_problems() + off_and_fallback_problems() + op_problems()
    host = chain.host_for(ctx["plugin"])
    for name, base in ctx["runs"].items():
        steps = family.chains(ctx["files"])[name]
        try:
            with C.override("blocks", backend=Counter("eager")):
                other = chain.run(host, steps)
        except Exception as err:  # noqa: BLE001
            problems.append(f"{name} under blocks: {type(err).__name__}: {err}")
            continue
        a, b = _arrays(base), _arrays(other)
        for key, t in a.items():
            u = b.get(key)
            if u is None or u.shape != t.shape:
                problems.append(f"{name}.{key} under blocks: output missing or reshaped")
            elif not torch.allclose(t.float(), u.float(), atol=2e-3, rtol=2e-3):
                problems.append(f"{name}.{key} under blocks: max difference {float((t.float() - u.float()).abs().max()):.3g}")
    return problems
