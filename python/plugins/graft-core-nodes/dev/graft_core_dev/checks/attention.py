"""Cross-family check of the attention call site (X4): dispatch decisions under fake capabilities (sm_89, sm_100, CPU, no
Triton; every fallback reason, grouped-query, exact and the int8 hint), then each family's tiny chains again with the sdpa math kernel
(equal to the default within tolerance) and with a backend that is not installed (identical output, falls back).
"""

from __future__ import annotations

import torch
from graft_core.components import attention as A
from graft_core_dev.tiny import chain

SM89 = A.Caps(device="cuda", capability=(8, 9), sage=True, flash=True, triton=True)
SM100 = A.Caps(device="cuda", capability=(10, 0), sage=True, flash=False, triton=True)
SM75 = A.Caps(device="cuda", capability=(7, 5), sage=True, flash=True, triton=True)
CPU = A.Caps(device="cpu")
NO_TRITON = A.Caps(device="cuda", capability=(8, 9), sage=True, flash=True, triton=False)
NOTHING = A.Caps(device="cuda", capability=(8, 9))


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


def run(family, ctx) -> list[str]:
    problems = dispatch_problems() + tensor_problems()
    host = chain.host_for(ctx["plugin"])
    for name, base in ctx["runs"].items():
        steps = family.chains(ctx["files"])[name]
        for variant, exact in (("sdpa_math", False), ("sage", True)):  # exact: a backend that is not installed must change nothing
            try:
                with A.using(variant):
                    other = chain.run(host, steps)
            except Exception as err:  # noqa: BLE001
                problems.append(f"{name} with {variant}: {type(err).__name__}: {err}")
                continue
            a, b = _arrays(base), _arrays(other)
            for key, t in a.items():
                u = b.get(key)
                if u is None or u.shape != t.shape:
                    problems.append(f"{name}.{key} with {variant}: output missing or reshaped")
                elif not torch.allclose(t.float(), u.float(), atol=2e-3, rtol=2e-3):
                    problems.append(f"{name}.{key} with {variant}: max difference {float((t.float() - u.float()).abs().max()):.3g}")
            if exact and base.hashes() != other.hashes():
                problems.append(f"{name} with the unavailable backend {variant}: not identical to the default")
    return problems
