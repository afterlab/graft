"""Cross-family check of the step cache (X3), on the CPU.

Toy cases (a toy DiT that runs two block stacks through `patches.run_blocks`, a toy network without them, both driven like
the sampler's model call with one row per conditioning entry): threshold 0 equals the uncached run bit for bit (fbcache and
teacache); a high threshold skips and stays finite; an input of another shape, dtype or device starts from a computed call; a
network whose output channels differ from its input's is never cached; changed conditioning entries (timestep-scheduled
conds) start from a computed call; cached differences are sliced per batch item (rows batched in one call, then called one by
one, each side gets its own slice); a joint audio-video input skips both parts together.

Per family: the first chain with a Sampler runs again with a Step cache node (auto) before the sampler: at threshold 0 every
output equals the plain run; at a high threshold at least one network call is skipped and every output is finite.
"""

from __future__ import annotations

import copy
import re
from types import SimpleNamespace

import torch
from graft_core import patches
from graft_core.sampling.ext.stepcache import cache
from graft_core_dev.tiny import chain
from torch import nn

SIGMAS = torch.linspace(1.0, 0.0, 9)


class Block(nn.Module):
    def __init__(self, width: int = 8, out: int | None = None) -> None:
        super().__init__()
        self.lin = nn.Linear(width, out or width)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y = torch.tanh(self.lin(h))
        return h + 0.1 * y if y.shape == h.shape else y


class ToyDiT(nn.Module):
    """[B, C, N] -> tokens [B, N, 8] -> two stacks through run_blocks -> [B, C, N]."""

    def __init__(self, channels: int = 4, out_channels: int | None = None, reshape_stack: bool = False) -> None:
        super().__init__()
        self.inp = nn.Linear(channels, 8)
        self.first = nn.ModuleList(Block() for _ in range(3))
        self.second = nn.ModuleList([Block(8, 6 if reshape_stack else 8), *(Block(6 if reshape_stack else 8) for _ in range(2))])
        self.out = nn.Linear(6 if reshape_stack else 8, out_channels or channels)
        self.runs = 0

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        self.runs += 1
        h = self.inp(x.transpose(1, 2)) + t.float().reshape(-1, 1, 1) * 0.01
        h = patches.run_blocks("toy.first", h, None, self.first)
        h = patches.run_blocks("toy.second", h, None, self.second)
        return self.out(h).transpose(1, 2)


class ToyUNet(nn.Module):
    """No run_blocks: teacache only. A tuple input is a joint audio-video latent."""

    def __init__(self, channels: int = 4, out_channels: int | None = None) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, out_channels or channels, 3, padding=1)
        self.runs = 0

    def forward(self, x, t):
        self.runs += 1
        if isinstance(x, tuple):
            return tuple(self.conv(p) * (1 + t.float().reshape(-1, 1, 1) * 0.001) for p in x)
        return self.conv(x) * (1 + t.float().reshape(-1, 1, 1) * 0.001)


class FakeMS:
    def percent_to_sigma(self, p: float) -> float:
        return float("inf") if p <= 0 else (0.0 if p >= 1 else 1.0 - p)


def _info(net: nn.Module, sigmas: torch.Tensor = SIGMAS):
    return SimpleNamespace(ms=FakeMS(), sigmas=sigmas, network=net, device=torch.device("cpu"), ctx=SimpleNamespace(log=None))


def _hook(net, method: str, threshold: float, **kw):
    h = cache.StepCache(_info(net), {"method": method, "threshold": threshold, "start_percent": 0.0, "end_percent": 1.0,
                                     "max_consecutive_skips": kw.pop("max_skips", 0), **kw})
    h.install()
    return h


def _rows(n: int = 2) -> list:
    return [SimpleNamespace(name=f"entry{i}") for i in range(n)]


def _x(step: int, b: int = 1, channels: int = 4, n: int = 6, dtype=torch.float32):
    g = torch.Generator().manual_seed(100)
    base = torch.randn(b, channels, n, generator=g)
    return (base * (1.0 - 0.01 * step)).to(dtype)


def _drive(net, hook, rows, steps: int = 8, *, x_for=None, rows_for=None, sigmas=SIGMAS):
    """One model call per step, rows batched; returns the outputs."""
    outs = []
    for i in range(steps):
        r = rows_for(i) if rows_for else rows
        x = (x_for or _x)(i)
        x_in = x.repeat(len(r), *[1] * (x.ndim - 1)) if torch.is_tensor(x) else tuple(p.repeat(len(r), 1, 1) for p in x)
        sigma = sigmas[i]
        t = torch.full((len(r),), float(sigma) * 1000)

        def network(xi, ti, s, rr, extra):
            return net(xi, ti)

        with torch.no_grad():
            outs.append(network(x_in, t, sigma, r, None) if hook is None else hook.model_call(network, x_in, t, sigma, r, None))
    return outs


def _done(hook) -> None:
    hook.restore()


def _eq(a, b) -> bool:
    la, lb = cache.leaves(a), cache.leaves(b)
    return la is not None and lb is not None and len(la) == len(lb) and all(torch.equal(x, y) for x, y in zip(la, lb))


def _finite(outs) -> bool:
    return all(bool(torch.isfinite(t).all()) for o in outs for t in cache.leaves(o))


def toy_problems() -> list[str]:
    problems: list[str] = []
    torch.manual_seed(0)
    for method, make in (("fbcache", ToyDiT), ("teacache", ToyDiT), ("teacache", ToyUNet), ("auto", ToyDiT), ("auto", ToyUNet)):
        net = make().eval()
        rows = _rows()
        plain = _drive(net, None, rows)
        hook = _hook(net, method, 0.0)
        zero = _drive(net, hook, rows)
        _done(hook)
        if not all(_eq(a, b) for a, b in zip(plain, zero)) or hook.skipped:
            problems.append(f"{method} on {make.__name__}: threshold 0 is not identical to the uncached run")
        want = "fbcache" if method == "fbcache" or (method == "auto" and make is ToyDiT) else "teacache"
        if hook.mode != want:
            problems.append(f"{method} on {make.__name__}: ran as {hook.mode}, expected {want}")
        hook = _hook(net, method, 10.0)
        net.runs = 0
        high = _drive(net, hook, rows)
        _done(hook)
        if hook.skipped < 1 or not _finite(high):
            problems.append(f"{method} on {make.__name__}: a high threshold skipped {hook.skipped} calls (finite: {_finite(high)})")
        if not _eq(high[0], plain[0]) or not _eq(high[-1], plain[-1]):
            problems.append(f"{method} on {make.__name__}: the first call or the last step was not computed")
        if hook.mode == "teacache" and net.runs != 8 - hook.skipped:
            problems.append(f"teacache on {make.__name__}: {net.runs} network runs for {hook.skipped} skips of 8 calls")
    if patches._runner.get("*") is not None:
        problems.append("the run_blocks fallback runner was not removed after restore")
    return problems


def invalidation_problems() -> list[str]:
    """Shape, dtype and device changes, changed conds, channel mismatch."""
    problems: list[str] = []
    torch.manual_seed(1)
    for method, make in (("fbcache", ToyDiT), ("teacache", ToyUNet)):
        net = make().eval()
        rows = _rows()

        def x_for(i):  # step 4 has another token count, step 6 another dtype
            if i == 4:
                return _x(i, n=10)
            return _x(i, dtype=torch.float64) if i == 6 else _x(i)

        net64 = copy.deepcopy(net)
        plain = []
        for i in range(8):
            m = net64.double() if i == 6 else net
            plain.append(_drive(m, None, rows, steps=1, x_for=lambda _j, i=i: x_for(i), sigmas=SIGMAS[i:])[0])
        hook = _hook(net, method, 10.0)
        outs = []
        for i in range(8):
            m = net64 if i == 6 else net
            if i == 6:
                hook._owned |= {id(mm) for mm in net64.modules()}
            outs += _drive(m, hook, rows, steps=1, x_for=lambda _j, i=i: x_for(i), sigmas=SIGMAS[i:])
        _done(hook)
        for i in (4, 5, 6, 7):
            if not _eq(outs[i], plain[i]):
                problems.append(f"{method}: the call after a {'shape' if i in (4, 5) else 'dtype'} change (step {i}) reused the cache")
        # device: with the device of every stored slot changed, the third call must be computed
        hook = _hook(net, method, 10.0)
        _drive(net, hook, rows, steps=2)
        for slot in hook.slots.values():
            slot.sig = tuple((s, dt, torch.device("meta")) for s, dt, _dev in slot.sig)
        skipped = hook.skipped
        third = _drive(net, hook, rows, steps=1, x_for=lambda _j: _x(2), sigmas=SIGMAS[2:])[0]
        _done(hook)
        if hook.skipped != skipped or not _eq(third, plain[2]):
            problems.append(f"{method}: a cache stored on another device was reused")
        # conds change: new entries at step 3 (same tensors) must be computed
        new = _rows()
        hook = _hook(net, method, 10.0)
        outs = _drive(net, hook, rows, rows_for=lambda i: rows if i < 3 else new)
        _done(hook)
        ref = _drive(net, None, rows)
        if not _eq(outs[3], ref[3]):
            problems.append(f"{method}: the step where the conditioning entries changed reused the cache")
    # input and output channels differ: teacache never caches
    net = ToyUNet(out_channels=8).eval()
    rows = _rows()
    hook = _hook(net, "teacache", 10.0)
    outs = _drive(net, hook, rows)
    _done(hook)
    plain = _drive(net, None, rows)
    if hook.skipped or not all(_eq(a, b) for a, b in zip(outs, plain)) or hook.off is None:
        problems.append("teacache: a network whose output channels differ from its input's was cached")
    # a stack that changes the hidden width is never skipped by fbcache (the first stack still decides)
    net = ToyDiT(reshape_stack=True).eval()
    hook = _hook(net, "fbcache", 10.0)
    outs = _drive(net, hook, rows)
    _done(hook)
    plain = _drive(net, None, rows)
    if not _finite(outs) or hook.skipped < 1:
        problems.append("fbcache: the first stack did not skip next to a reshaping stack")
    if any(k[1][0] == "toy.second" for k in hook.slots):
        problems.append("fbcache: a stack whose output differs in shape from its input was cached")
    return problems


def slicing_problems() -> list[str]:
    """Rows batched in one call, then called one by one: each side reuses its own slice; joint AV skips together."""
    problems: list[str] = []
    torch.manual_seed(2)
    for method, make in (("fbcache", ToyDiT), ("teacache", ToyUNet)):
        net = make().eval()
        pos, neg = _rows()
        hook = _hook(net, method, 10.0)
        _drive(net, hook, [pos, neg], steps=2)
        before = hook.skipped
        # step 2: each side alone (batch 1); the cache must hand each side its own slice
        x = _x(2)
        t = torch.full((1,), float(SIGMAS[2]) * 1000)
        with torch.no_grad():
            got = [hook.model_call(lambda xi, ti, s, rr, e: net(xi, ti), x, t, SIGMAS[2], [r], None) for r in (pos, neg)]
        _done(hook)
        if hook.skipped != before + 2:
            problems.append(f"{method}: the sides called one by one after a batched call were not served from the cache "
                            f"({hook.skipped - before} skips)")
        elif any(o.shape != x.shape for o in got) or not _finite(got):
            problems.append(f"{method}: a per-side cached call has the wrong shape or is not finite")
    # CFG sides differ: distinct conditioning (here: distinct per-row input) gives distinct cached slices
    net = ToyUNet().eval()
    pos, neg = _rows()
    hook = _hook(net, "teacache", 10.0)
    for i in range(3):
        x = torch.cat([_x(i), -_x(i)])
        t = torch.full((2,), float(SIGMAS[i]) * 1000)
        with torch.no_grad():
            out = hook.model_call(lambda xi, ti, s, rr, e: net(xi, ti), x, t, SIGMAS[i], [pos, neg], None)
    _done(hook)
    if hook.skipped < 1:
        problems.append("teacache: no skip with two sides")
    else:
        with torch.no_grad():
            exact = net(x, t)
        if (out[0] - exact[0]).abs().max() > 0.5 or (out[1] - exact[1]).abs().max() > 0.5:
            problems.append("teacache: a side got the other side's cached difference")
    # joint audio-video: both parts skip together
    net = ToyUNet().eval()
    hook = _hook(net, "teacache", 10.0)
    outs = _drive(net, hook, _rows(), x_for=lambda i: (_x(i), _x(i, n=12)))
    _done(hook)
    if hook.skipped < 1 or net.runs + hook.skipped != 8 or not all(isinstance(o, tuple) and len(o) == 2 for o in outs):
        problems.append("teacache: the joint audio-video parts did not skip together")
    return problems


def ve_problems() -> list[str]:
    """Variance-exploding models (SD 1.5, SDXL): a skipped call is the model's own prediction at the new sigma for the noise
    estimate it kept. An oracle network on the exact path x = x0 + sigma * noise predicts eps or v from that x0 and noise:
    every skipped call must equal the oracle (a stale v, or a stale output-minus-input difference, would not), and with the
    measured rate the estimate stays 0 so every call after the first two can skip."""
    from graft_core.sampling.model_sampling import DiscreteSchedule

    problems: list[str] = []
    sigmas = torch.tensor([14.6, 10.0, 7.0, 5.0, 3.5, 2.5, 1.7, 1.2, 0.0])
    g = torch.Generator().manual_seed(3)
    x0, noise = torch.randn(1, 4, 6, generator=g), torch.randn(1, 4, 6, generator=g)
    for pred in ("eps", "v"):
        ms = DiscreteSchedule(prediction=pred)
        info = SimpleNamespace(ms=ms, sigmas=sigmas, network=nn.Identity(), device=torch.device("cpu"), ctx=SimpleNamespace(log=None))
        hook = cache.StepCache(info, {"method": "teacache", "threshold": 0.05, "start_percent": 0.0, "end_percent": 1.0,
                                      "max_consecutive_skips": 0})
        hook.install()
        runs, worst = [0], 0.0
        rows = _rows(1)
        for i in range(len(sigmas) - 1):
            s = sigmas[i]
            x = x0 + s * noise
            exact = ms.from_x0(x0, x, s)

            def network(xi, ti, ss, rr, extra):
                runs[0] += 1
                return ms.from_x0(x0, xi / ms.c_in(ss), ss)

            with torch.no_grad():
                got = hook.model_call(network, x * ms.c_in(s), ms.model_time(s).reshape(1), s, rows, None)
            worst = max(worst, float((got - exact).abs().max() / exact.abs().max()))
        hook.restore()
        if worst > 1e-4:
            problems.append(f"teacache {pred}: a skipped call differs from the model's prediction at its sigma (rel {worst:.2e})")
        if hook.skipped < len(sigmas) - 1 - 3 or runs[0] + hook.skipped != len(sigmas) - 1:
            problems.append(f"teacache {pred}: {hook.skipped} skips, {runs[0]} runs on an exact path (expected all but the "
                            f"first two and the last step to skip)")
    return problems


# ---- per family ---------------------------------------------------------------------------------------------------


def _with_cache(steps: list[dict], threshold: float, min_steps: int = 0) -> list[dict] | None:
    steps = copy.deepcopy(steps)
    for i, step in enumerate(steps):
        model = step.get("inputs", {}).get("model")
        if step["node"] == "Sampler" and isinstance(model, dict) and "$from" in model:
            node = {"id": "stepcache", "node": "StepCache", "inputs": {"model": model, "method": "auto", "threshold": threshold,
                                                                        "start_percent": 0.0, "end_percent": 1.0,
                                                                        "max_consecutive_skips": 0}}
            step["inputs"]["model"] = {"$from": "stepcache.model"}
            if min_steps:
                step["inputs"]["steps"] = max(int(step["inputs"].get("steps", 1)), min_steps)
            return [*steps[:i], node, *steps[i:]]
    return None


def _arrays(run) -> dict[str, torch.Tensor]:
    return {key: t for key, o in run.outputs.items() for _, t in chain._tensors(o.value) if t.is_floating_point()}


def run(family, ctx) -> list[str]:
    problems = toy_problems() + invalidation_problems() + slicing_problems() + ve_problems()
    host = chain.host_for(ctx["plugin"])
    if "StepCache" not in host.nodes:
        return problems
    chains = family.chains(ctx["files"])
    for name, base in ctx["runs"].items():
        zero = _with_cache(chains[name], 0.0)
        if zero is None:
            continue
        try:
            other = chain.run(host, zero)
        except Exception as err:  # noqa: BLE001
            problems.append(f"{name} with a step cache at threshold 0: {type(err).__name__}: {err}")
            break
        a, b = _arrays(base), _arrays(other)
        for key, t in a.items():
            if key not in b or not torch.equal(t, b[key]):
                problems.append(f"{name}.{key}: the step cache at threshold 0 changed the output")
        high = _with_cache(chains[name], 10.0, min_steps=4)
        try:
            other = chain.run(host, high)
        except Exception as err:  # noqa: BLE001
            problems.append(f"{name} with a step cache at threshold 10: {type(err).__name__}: {err}")
            break
        found = [re.search(r"step cache \(.*\): skipped (\d+) of (\d+) network calls", line) for line in other.logs]
        records = [(int(m.group(1)), int(m.group(2))) for m in found if m]
        per_step = any("its own output head for every step" in line for line in other.logs)  # H3-Image: nothing to reuse
        if not records or (sum(r[0] for r in records) < 1 and not per_step):
            problems.append(f"{name}: a step cache at threshold 10 skipped no network call (log: {records})")
        if not all(o.finite for o in other.outputs.values()):
            problems.append(f"{name}: a step cache at threshold 10 gave non-finite outputs")
        break  # one chain per family
    return problems
