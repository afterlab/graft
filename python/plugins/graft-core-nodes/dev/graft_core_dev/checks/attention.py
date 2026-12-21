"""Cross-family check of the attention call site (X4): dispatch decisions under fake capabilities (sm_89, sm_100, CPU, no
Triton; every fallback reason, grouped-query, exact and the int8 hint), then each family's tiny chains again with the sdpa math kernel
and with a backend that is not installed (identical output, falls back).

The chains compute in the dtype of their files, mostly bf16, where one rounding is 0.4 % (eps 7.8e-3): two correct kernels give pictures
that differ by a few hundredths, because every sampling step carries the roundings on. So the kernels are compared where they run,
and the whole chain against what roundings of that size do to it:

- every call, both kernels against the same call in float64, in units of eps(dtype) * max|V| (attention is a weighted mean of V, so
  its rounding error scales with that). Half types are computed in float32 and rounded once at the end: at most 0.5, measured 0.52;
  the limit is 1. float32 adds up the roundings of the dot products and of the sum, so the limit grows with the number of keys n:
  8 (1e-6 of V) up to 64 keys, sqrt(n) above. Most calls measure under 3. The worst are sums of equal terms, whose roundings all go
  the same way: zeroed image tokens, the negative of TRELLIS.2, are 1029 equal rows, and the weights times V written out in float32
  is off by 17.9 there, just as the math kernel is (the weights themselves are right to 0.03). A kernel that is wrong is off by
  thousands: one rounding to bf16 is 65536;
- every chain output with the math kernel against the default, at most NOISE_FACTOR times what the default run changes by when
  each attention output gets a random error of one rounding (or the float32 tolerance, when that is larger).
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import torch
from graft_core.components import attention as A
from graft_core_dev.tiny import chain

SM89 = A.Caps(device="cuda", capability=(8, 9), sage=True, flash=True, triton=True)
SM100 = A.Caps(device="cuda", capability=(10, 0), sage=True, flash=False, triton=True)
SM75 = A.Caps(device="cuda", capability=(7, 5), sage=True, flash=True, triton=True)
CPU = A.Caps(device="cpu")
NO_TRITON = A.Caps(device="cuda", capability=(8, 9), sage=True, flash=True, triton=False)
NOTHING = A.Caps(device="cuda", capability=(8, 9))

HALF_LIMIT, FULL_LIMIT = 1.0, 8.0  # error of one call in eps(dtype) * max|V|; see `limit` for float32 over many keys
NOISE_FACTOR = 4.0
TOLERANCE = 2e-3  # chain outputs whose attention runs in float32


def _call(**kw) -> A.Call:
    base = {"dtype": torch.bfloat16, "head_dim": 128, "heads": 24, "kv_heads": 24}
    return A.Call(**{**base, **kw})


def dispatch_problems() -> list[str]:
    cases = [
        # (name, choice, call, caps, expected backend, a substring of the reason or None)
        ("sage on sm_89", "sage", _call(), SM89, "sage", None),
        ("sage on sm_100", "sage", _call(), SM100, "sage", None),
        ("flash on sm_89", "flash", _call(), SM89, "flash", None),
        ("flash not installed on sm_100", "flash", _call(), SM100, "sdpa", "not installed"),
        ("sage on cpu", "sage", _call(), CPU, "sdpa", "not a CUDA"),
        ("sage without triton", "sage", _call(), NO_TRITON, "sdpa", "Triton"),
        ("sage not installed", "sage", _call(), NOTHING, "sdpa", "not installed"),
        ("sage on sm_75", "sage", _call(), SM75, "sdpa", "below 8.0"),
        ("sage with a mask", "sage", _call(has_mask=True), SM89, "sdpa", "mask"),
        ("flash with a mask and causal", "flash", _call(has_mask=True, causal=True), SM89, "sdpa", "mask with causal"),
        ("sage in fp32", "sage", _call(dtype=torch.float32), SM89, "sdpa", "float32"),
        ("sage head dim 80", "sage", _call(head_dim=80), SM89, "sdpa", "head dimension"),
        ("flash head dim 300", "flash", _call(head_dim=300), SM89, "sdpa", "head dimension"),
        ("sage exact", "sage", _call(exact=True), SM89, "sdpa", "exact"),
        ("flash exact stays flash", "flash", _call(exact=True), SM89, "flash", None),
        ("sage grouped-query", "sage", _call(kv_heads=8), SM89, "sdpa", "grouped"),
        ("flash grouped-query", "flash", _call(kv_heads=8), SM89, "flash", None),
        ("auto with sage", "auto", _call(), SM89, "sage", None),
        ("auto without sage", "auto", _call(), NOTHING, "sdpa", None),
        ("auto with a mask settles for sdpa quietly", "auto", _call(has_mask=True), SM89, "sdpa", None),
        ("auto exact", "auto", _call(exact=True), SM89, "sdpa", None),
        ("auto with an int8 hint", "auto", _call(hint=("int8",)), SM89, "sage", None),
        ("auto with a sdpa hint", "auto", _call(hint=("sdpa",)), SM89, "sdpa", None),
        ("explicit sdpa ignores the int8 hint", "sdpa", _call(hint=("int8",)), SM89, "sdpa", None),
        ("explicit flash ignores the int8 hint", "flash", _call(hint=("int8",)), SM89, "flash", None),
        ("sdpa variant stays", "sdpa_math", _call(), SM89, "sdpa_math", None),
    ]
    problems = []
    for name, choice, call, caps, want, reason in cases:
        got, why = A.decide(choice, call, caps)
        if got != want:
            problems.append(f"{name}: chose {got}, expected {want}")
        elif (reason is None) != (why is None) or (reason is not None and reason not in (why or "")):
            problems.append(f"{name}: reason {why!r}, expected one with {reason!r}")
    return problems


def tensor_problems() -> list[str]:
    """CPU numerics: grouped-query equals repeated K/V, the variants agree with the default, a missing backend falls back."""
    g = torch.Generator().manual_seed(0)
    q = torch.randn(2, 8, 16, 32, generator=g)
    k, v = torch.randn(2, 2, 24, 32, generator=g), torch.randn(2, 2, 24, 32, generator=g)
    problems = []
    ref = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1))
    if not torch.equal(A.attention(q, k, v, kv_heads=2), ref):
        problems.append("grouped-query attention differs from repeated K/V")
    plain = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1))
    with A.using("sdpa_math"):
        if not torch.allclose(A.attention(q, k, v), plain, atol=1e-5):
            problems.append("sdpa_math differs from the default")
    with A.using("sage"):
        if not torch.equal(A.attention(q, k, v), ref):
            problems.append("an unavailable backend did not fall back to identical output")
    mask = torch.rand(1, 1, 16, 24, generator=g) > 0.3
    bshd = A.attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), mask=mask, layout="bshd", kv_heads=2)
    if not torch.equal(bshd.transpose(1, 2), A.attention(q, k, v, mask=mask)):
        problems.append("bshd layout differs from bhsd")
    # extra leading batch dims (windows x batch, as the shifted-window Swin of BiRefNet passes them) with a 5-dim mask
    q5, k5, v5 = (torch.randn(2, 3, 4, 9, 16, generator=g) for _ in range(3))
    mask5 = torch.randn(1, 3, 4, 9, 9, generator=g)
    flat = torch.nn.functional.scaled_dot_product_attention(q5.reshape(6, 4, 9, 16), k5.reshape(6, 4, 9, 16), v5.reshape(6, 4, 9, 16),
                                                           attn_mask=mask5.expand(2, -1, -1, -1, -1).reshape(6, 4, 9, 9))
    got5 = A.attention(q5, k5, v5, mask=mask5)
    if got5.shape != q5.shape or not torch.allclose(got5.reshape(6, 4, 9, 16), flat, atol=1e-6):
        problems.append("attention over 5-dim tensors with a 5-dim mask differs from the folded call")
    if not torch.allclose(A.attention(q5, k5, v5, mask=mask5[0]), got5, atol=1e-6):  # a 4-dim mask broadcasts
        problems.append("a 4-dim mask over 5-dim tensors does not broadcast")
    try:
        A.attention(q, k, v, kv_heads=4)
    except ValueError:
        pass
    else:
        problems.append("a wrong kv_heads was accepted")
    return problems


def _arrays(run) -> dict[str, torch.Tensor]:
    return {key: t for key, o in run.outputs.items() for _, t in chain._tensors(o.value) if t.is_floating_point()}


@contextlib.contextmanager
def _calls(change) -> Iterator[None]:
    """Every sdpa call of the block goes through `change(output, call, args)`."""
    call = A._sdpa_call
    A._sdpa_call = lambda *args: change(call(*args), call, args)
    try:
        yield
    finally:
        A._sdpa_call = call


def call_error(out: torch.Tensor, call, args) -> float:
    """The largest error of one attention output against the same call in float64, in eps(dtype) * max|V|."""
    q, k, v, mask, causal, scale, _ = args
    exact = call(q.double(), k.double(), v.double(), mask.double() if mask is not None and mask.is_floating_point() else mask, causal, scale,
                 "sdpa_math")
    return float((out.double() - exact).abs().max()) / (torch.finfo(q.dtype).eps * max(float(v.abs().max()), 1e-30))


def limit(dtype: torch.dtype, keys: int) -> float:
    """The error allowed for one call over `keys` keys, in eps(dtype) * max|V|."""
    return max(FULL_LIMIT, keys**0.5) if dtype == torch.float32 else HALF_LIMIT


def kernel_problems(host, steps) -> tuple[list[str], object]:
    """The chain with the math kernel, every call of it and the default kernel's on the same tensors measured; and the run."""
    worst: dict[tuple[str, torch.dtype], tuple[float, float]] = {}  # the error nearest to (or farthest over) its limit, and that limit

    def measure(out, call, args):
        for kernel, got in (("math", out), ("default", call(*args[:-1], None))):
            found = call_error(got, call, args), limit(out.dtype, args[1].shape[-2])
            worst[kernel, out.dtype] = max(worst.get((kernel, out.dtype), (0.0, 1.0)), found, key=lambda e: e[0] / e[1])
        return out

    with _calls(measure), A.using("sdpa_math"):
        other = chain.run(host, steps)
    return [f"{kernel} kernel in {str(dtype).removeprefix('torch.')}: error {err:.2f} eps * max|V|, limit {allowed:.1f}"
            for (kernel, dtype), (err, allowed) in worst.items() if not err <= allowed], other


def noisy(host, steps):
    """The chain with the default kernel and a random error of up to half an eps of max|V| on every attention output."""
    gen = torch.Generator().manual_seed(0)

    def disturb(out, _call, args):
        size = torch.finfo(out.dtype).eps * float(args[2].abs().max())
        noise = torch.rand(out.shape, generator=gen, dtype=torch.float64).to(out.device)  # drawn on the CPU: the same noise on any device
        return (out.double() + (noise - 0.5) * size).to(out.dtype)

    with _calls(disturb):
        return chain.run(host, steps)


def _difference(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max()) if a.numel() else 0.0


def run(family, ctx) -> list[str]:
    problems = dispatch_problems() + tensor_problems()
    host = chain.host_for(ctx["plugin"])
    for name, base in ctx["runs"].items():
        steps = family.chains(ctx["files"])[name]
        noise = None
        for variant, exact in (("sdpa_math", False), ("sage", True)):  # exact: a backend that is not installed must change nothing
            try:
                if exact:
                    with A.using(variant):
                        other = chain.run(host, steps)
                else:
                    found, other = kernel_problems(host, steps)
                    problems += [f"{name}: {p}" for p in found]
            except Exception as err:  # noqa: BLE001
                problems.append(f"{name} with {variant}: {type(err).__name__}: {err}")
                continue
            a, b = _arrays(base), _arrays(other)
            for key, t in a.items():
                u = b.get(key)
                if u is None or u.shape != t.shape:
                    problems.append(f"{name}.{key} with {variant}: output missing or reshaped")
                elif not exact and not torch.allclose(t.float(), u.float(), atol=TOLERANCE, rtol=TOLERANCE):
                    noise = noise or _arrays(noisy(host, steps))
                    allowed = NOISE_FACTOR * _difference(t, noise[key])
                    if _difference(t, u) > allowed:
                        problems.append(f"{name}.{key} with {variant}: max difference {_difference(t, u):.3g}, one rounding per call gives "
                                        f"{allowed / NOISE_FACTOR:.3g}")
            if exact and base.hashes() != other.hashes():
                problems.append(f"{name} with the unavailable backend {variant}: not identical to the default")
    return problems
