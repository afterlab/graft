"""The one attention call site every network uses (seam SM17): `attention(q, k, v, ...)`.

Backends. The user choices are `auto`, `sdpa`, `sage` and `flash` (worker setting `GRAFT_ATTENTION`, or the `attention` key of a model
descriptor written by Model Attention, which wins over the setting). `sdpa` is PyTorch's scaled dot-product attention, called exactly as
a network would call it for small inputs (bit-identical to a direct `F.scaled_dot_product_attention`); `sage` (SageAttention) and
`flash` (flash-attn) are feature-detected at call time and are never dependencies. `auto` is sage when installed and the call
suits it, else sdpa. The sdpa kernel variants (`sdpa_flash`, `sdpa_efficient`, `sdpa_math`) are internal: fallbacks and the cross-family
check use them, they are not user choices.

Every call that the chosen backend cannot take falls back to sdpa (attention mask, fp32, head dimension, causal with a mask, CPU,
compute capability, an `exact` call, a runtime error); the fallback is logged once per (backend, reason) and is never an error. Which
backend takes a call is decided by `decide()`, a pure function of the call's facts and the machine's capabilities, so it is checked
without a GPU.

- `kv_heads`: K and V carry fewer heads than Q (grouped-query attention). `enable_gqa` is passed to sdpa only when PyTorch says a fused
  kernel takes that call, else K and V are repeated per group.
- `exact`: the call must not run on a lossy backend (sage quantises Q and K to int8). Set at image cross-attention of image-to-video
  models and in encoders whose outputs are compared or thresholded.
- `hint`: a preference stored in a model file for one layer (ComfyUI `comfy_attention.config`: one name or an ordered list); `int8` maps to
  sage where supported. An explicit user choice other than `auto` wins over a hint.
- sdpa for large inputs runs under `sdpa_kernel([flash, cudnn, efficient, math], set_priority=True)`; below ~128k query elements the
  context is skipped (cuDNN first in the order slows decode-sized calls). The decision is cached per dtype, device and shape class.
- Masks are passed on as given (broadcastable), never expanded.

Compiled models (X5). The call traces under torch.compile without a graph break: the decision reads a capability table that
`prime()` filled before the trace (the compile wrapper does it), logging is skipped while tracing, and sage and flash run as the
custom ops `graft::sage_attn` and `graft::flash_attn` (each with a fake implementation), so the compiled graph holds one opaque
node for them and never imports the backend. The ops fall back to sdpa on a runtime error, as the eager call does.

Encoders built from transformers classes take `attn_implementation=hf_impl()`.
"""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import logging
import os
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from graft.memory import is_out_of_memory

log = logging.getLogger("graft.attention")
_compiling = torch.compiler.is_compiling  # True while torch.compile traces a call (see "Compiled models" in the module docstring)

USER_CHOICES = ("auto", "sdpa", "sage", "flash")
INTERNAL = ("sdpa_flash", "sdpa_efficient", "sdpa_math")
ENV = "GRAFT_ATTENTION"
SDPA_FUSED_MIN_ELEMENTS = 128 * 1024  # query elements below which the sdpa kernel-priority context is skipped
_HALF = (torch.float16, torch.bfloat16)

_override: list[str] = []  # innermost `using()` last


# ----------------------------------------------------------------------------------------------------------------- capabilities


@dataclass(frozen=True)
class Caps:
    """What the machine offers: device kind, CUDA compute capability, and which optional backends import."""

    device: str  # cuda | cpu | other
    capability: tuple[int, int] | None = None
    sage: bool = False
    flash: bool = False
    triton: bool = False


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


@functools.lru_cache(maxsize=1)
def _installed() -> tuple[bool, bool, bool]:
    return _has("sageattention"), _has("flash_attn"), _has("triton")


_caps: dict[str, Caps] = {}


def caps_for(device: torch.device) -> Caps:
    """The capabilities for `device`, computed once per device. While tracing only the table is read: an unprimed CUDA device
    counts as "other" (every call runs on sdpa) instead of querying the driver inside the trace."""
    key = str(device)
    caps = _caps.get(key)
    if caps is None:
        if device.type != "cuda":
            caps = Caps(device="cpu" if device.type == "cpu" else "other")
        elif _compiling():
            return Caps(device="other")
        else:
            sage, flash, triton = _installed()
            caps = Caps(device="cuda", capability=torch.cuda.get_device_capability(device), sage=sage, flash=flash, triton=triton)
        if not _compiling():
            _caps[key] = caps
    return caps


def prime(device: torch.device) -> None:
    """Fill the capability table for `device` (call before a compiled model runs)."""
    caps_for(device)


# ---------------------------------------------------------------------------------------------------------------------- choice


def configured() -> str:
    """The worker setting: `GRAFT_ATTENTION`, one of the user choices (anything else counts as `auto`, logged once)."""
    return normalise(os.environ.get(ENV, "auto"))


def normalise(value: str | None) -> str:
    name = (value or "auto").strip().lower()
    if name in USER_CHOICES:
        return name
    _once(("setting", name), f"attention backend {name!r} is not one of {', '.join(USER_CHOICES)}: using auto")
    return "auto"


def choice_for(descriptor: dict[str, Any] | None = None) -> str:
    """The choice in force: the innermost `using()`, else the descriptor's `attention` key, else the worker setting."""
    if _override:
        return _override[-1]
    key = (descriptor or {}).get("attention")
    return normalise(key) if key else configured()


@contextlib.contextmanager
def using(choice: str | None) -> Iterator[None]:
    """Run with `choice` (a user choice, a descriptor's `attention` key, or an internal sdpa variant) for every attention call.
    `None` changes nothing. The sampler enters it with the model's descriptor key."""
    if choice is None:
        yield
        return
    _override.append(choice if choice in INTERNAL else normalise(choice))
    try:
        yield
    finally:
        _override.pop()


def missing(choice: str | None) -> str | None:
    """Why this machine never runs the backend a model asks for (None: it can, or it was not asked for one)."""
    sage, flash, _ = _installed()
    package = {"sage": None if sage else "SageAttention", "flash": None if flash else "flash-attn"}.get((choice or "").strip().lower())
    return f"{package} is not installed, and every call runs on sdpa" if package else None


_logged: set[tuple] = set()


def _once(key: tuple, message: str) -> None:
    if _compiling():
        return
    if key not in _logged:
        _logged.add(key)
        log.info(message)


# ------------------------------------------------------------------------------------------------------------------- dispatch


@dataclass(frozen=True)
class Call:
    """The facts of one attention call that decide its backend."""

    dtype: torch.dtype
    head_dim: int
    heads: int
    kv_heads: int
    has_mask: bool = False
    causal: bool = False
    exact: bool = False
    hint: tuple[str, ...] = ()


def _hint_wants_sage(hint: tuple[str, ...]) -> bool:
    return bool(hint) and hint[0] in ("int8", "sage", "auto")


def refusal(backend: str, call: Call, caps: Caps) -> str | None:
    """Why `backend` (sage or flash) cannot take `call` on this machine; None when it can."""
    if caps.device != "cuda" or caps.capability is None:
        return "not a CUDA device"
    if backend == "sage":
        if not caps.sage:
            return "SageAttention is not installed"
        if not caps.triton:
            return "no Triton"
        if caps.capability < (8, 0):
            return f"compute capability {caps.capability[0]}.{caps.capability[1]} is below 8.0"
        if call.exact:
            return "the call needs exact attention and sage quantises"
        if call.has_mask:
            return "attention mask"
        if call.dtype not in _HALF:
            return f"dtype {str(call.dtype).removeprefix('torch.')} (fp16 or bf16 only)"
        if call.head_dim not in (64, 96, 128):
            return f"head dimension {call.head_dim} (64, 96 or 128 only)"
        if call.kv_heads != call.heads:
            return "grouped-query attention"
        return None
    if backend == "flash":
        if not caps.flash:
            return "flash-attn is not installed"
        if caps.capability < (8, 0):
            return f"compute capability {caps.capability[0]}.{caps.capability[1]} is below 8.0"
        if call.has_mask:
            return "attention mask" + (" with causal" if call.causal else "")
        if call.dtype not in _HALF:
            return f"dtype {str(call.dtype).removeprefix('torch.')} (fp16 or bf16 only)"
        if call.head_dim > 256 or call.head_dim % 8:
            return f"head dimension {call.head_dim}"
        return None
    return f"unknown backend {backend}"


def decide(choice: str, call: Call, caps: Caps) -> tuple[str, str | None]:
    """(backend, why) for a call: the backend that takes it (`sage`, `flash` or `sdpa`) and, when a wanted backend could
    not take it, the reason. `choice` is a user choice or an internal sdpa variant."""
    if choice in INTERNAL or choice == "sdpa":
        return choice, None
    want = choice
    if choice == "auto":
        # a layer hint (int8 -> sage, sdpa -> sdpa) is read only under auto; auto then tries sage and quietly settles for sdpa
        if call.hint and not _hint_wants_sage(call.hint):
            return "sdpa", None
        return ("sage", None) if caps.sage and refusal("sage", call, caps) is None else ("sdpa", None)
    why = refusal(want, call, caps)
    return (want, None) if why is None else ("sdpa", why)


def hf_impl() -> str:
    """The transformers `attn_implementation` matching the backend in force (`flash_attention_2` only when flash-attn is installed)."""
    return "flash_attention_2" if choice_for() == "flash" and _installed()[1] else "sdpa"


# ------------------------------------------------------------------------------------------------------------------------ call


def _repeat_kv(t: torch.Tensor, groups: int) -> torch.Tensor:
    return t if groups == 1 else t.repeat_interleave(groups, dim=1)


def _fused_takes_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, causal: bool) -> bool:
    """True when PyTorch's flash or memory-efficient kernel accepts this grouped-query call (needs `enable_gqa`)."""
    if q.device.type != "cuda":
        return False
    try:
        from torch.backends.cuda import SDPAParams, can_use_efficient_attention, can_use_flash_attention

        params = SDPAParams(q, k, v, mask, 0.0, causal, True)
        return bool(can_use_flash_attention(params, False) or can_use_efficient_attention(params, False))
    except (ImportError, RuntimeError, TypeError):
        return False


@functools.lru_cache(maxsize=256)
def _sdpa_uses_priority(dtype: torch.dtype, device: str, shape_class: tuple[int, int, int, int]) -> bool:
    """Whether a call of this shape class runs under the kernel-priority context (cached per dtype, device, shape class)."""
    if not device.startswith("cuda"):
        return False
    b, h, sq, d = shape_class
    return b * h * sq * d >= SDPA_FUSED_MIN_ELEMENTS


def _shape_class(q: torch.Tensor) -> tuple[int, int, int, int]:
    b, h, sq, d = q.shape
    return b, h, 1 << max(0, (sq - 1).bit_length()), d


def _sdpa(q, k, v, mask, causal, scale, gqa: bool, variant: str | None = None) -> torch.Tensor:
    kwargs: dict[str, Any] = {"attn_mask": mask, "is_causal": causal, "scale": scale}
    if gqa:
        kwargs["enable_gqa"] = True
    if variant is not None:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        kind = {"sdpa_flash": SDPBackend.FLASH_ATTENTION, "sdpa_efficient": SDPBackend.EFFICIENT_ATTENTION,
                "sdpa_math": SDPBackend.MATH}[variant]
        with sdpa_kernel([kind]):
            return F.scaled_dot_product_attention(q, k, v, **kwargs)
    if (q.numel() >= SDPA_FUSED_MIN_ELEMENTS and q.device.type == "cuda") if _compiling() else _sdpa_uses_priority(
            q.dtype, str(q.device), _shape_class(q)):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        order = [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        with sdpa_kernel(order, set_priority=True):
            return F.scaled_dot_product_attention(q, k, v, **kwargs)
    return F.scaled_dot_product_attention(q, k, v, **kwargs)


def _run_sage(q, k, v, causal, scale) -> torch.Tensor:
    from sageattention import sageattn

    return sageattn(q, k, v, tensor_layout="HND", is_causal=causal, sm_scale=scale)


def _run_flash(q, k, v, causal, scale) -> torch.Tensor:
    from flash_attn import flash_attn_func

    out = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), softmax_scale=scale, causal=causal)
    return out.transpose(1, 2)


def _guarded(backend: str, run, q, k, v, causal, scale) -> torch.Tensor:
    """`run` (the backend) and, when it raises anything but out-of-memory, sdpa (logged once). Only calls the dispatcher has
    already checked reach here, so sdpa takes them unmasked and with the same head counts."""
    error = None
    try:
        return run(q, k, v, causal, scale)
    except (RuntimeError, ValueError, TypeError, ImportError, AssertionError) as err:
        if is_out_of_memory(err):
            raise
        error = f"{type(err).__name__}: {err}"
    _once((backend, error), f"attention backend {backend} failed ({error}): using sdpa")  # outside the except block: no tensors held
    return _sdpa_call(q, k, v, None, causal, scale, None)


@torch.library.custom_op("graft::sage_attn", mutates_args=())
def _sage_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool, scale: float | None) -> torch.Tensor:
    return _guarded("sage", _run_sage, q, k, v, causal, scale)


@_sage_op.register_fake
def _(q, k, v, causal, scale):
    return torch.empty_like(q)


@torch.library.custom_op("graft::flash_attn", mutates_args=())
def _flash_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool, scale: float | None) -> torch.Tensor:
    return _guarded("flash", _run_flash, q, k, v, causal, scale)


@_flash_op.register_fake
def _(q, k, v, causal, scale):
    return torch.empty_like(q)


_local = threading.local()


def set_hook(hook):
    """Install the call-site hook (guiders, `sampling/ext/guiders`) for this thread (None removes it); returns the previous one.
    Every call goes through `hook(q, k, v, mask=, causal=, scale=, run=)` with the tensors in `[B, H, S, D]`, `run(q, k, v, mask,
    causal, scale)` the sdpa call; it returns the output in `[B, H, Sq, D]`. Without a hook the call is dispatched as below."""
    previous = getattr(_local, "hook", None)
    _local.hook = hook
    return previous


def _hook_run(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, causal: bool, scale: float | None) -> torch.Tensor:
    return _sdpa_call(q, k, v, mask, causal, scale, None)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, mask: torch.Tensor | None = None, causal: bool = False,
              scale: float | None = None, layout: Literal["bhsd", "bshd"] = "bhsd", kv_heads: int | None = None,
              exact: bool = False, hint: str | list[str] | tuple[str, ...] | None = None, own: bool | None = None) -> torch.Tensor:
    """Attention over `[B, H, S, D]` tensors (`layout="bshd"`: `[B, S, H, D]` in and out); `mask` is a boolean or additive
    mask broadcastable to `[B, H, Sq, Sk]`. K and V may carry `kv_heads` heads (a divisor of Q's) for grouped-query attention;
    `exact` refuses lossy backends for this call; `hint` is a per-layer backend preference from the model file. Extra leading
    batch dims (`[..., H, S, D]`, e.g. windows x batch) are folded into B for the call and restored after it; the mask then
    broadcasts to `[..., H, Sq, Sk]`. `own` says whether this is the layer's self-attention of the latent's tokens (its own keys then come last),
    for guidance that counts and perturbs those; None: when queries and keys are equally many."""
    if q.dim() != 4:
        return _folded(q, k, v, mask=mask, causal=causal, scale=scale, layout=layout, kv_heads=kv_heads, exact=exact, hint=hint, own=own)
    if layout == "bshd":
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    heads, got = q.shape[1], k.shape[1]
    if kv_heads is not None and kv_heads != got:
        raise ValueError(f"kv_heads={kv_heads} but K carries {got} heads")
    if heads % got:
        raise ValueError(f"{heads} query heads are not a multiple of {got} key/value heads")
    hook = getattr(_local, "hook", None)
    if hook is not None:
        out = hook(q, k, v, mask=mask, causal=causal, scale=scale, run=_hook_run, **({} if own is None else {"own": own}))
        return out.transpose(1, 2) if layout == "bshd" else out
    hints = (hint,) if isinstance(hint, str) else tuple(hint or ())
    choice = choice_for()
    out = None
    if choice in INTERNAL:
        out = _sdpa_call(q, k, v, mask, causal, scale, choice)
    elif choice != "sdpa":
        call = Call(dtype=q.dtype, head_dim=q.shape[-1], heads=heads, kv_heads=got, has_mask=mask is not None, causal=causal,
                    exact=exact, hint=hints)
        # an explicit user choice wins over a hint: only auto reads it
        backend, why = decide(choice, call, caps_for(q.device))
        if why is not None:
            _once((choice, why), f"attention backend {choice} cannot take this call ({why}): using sdpa")
        if backend == "sage":
            out = _sage_op(q, k, v, causal, scale)
        elif backend == "flash":
            out = _flash_op(q, k, v, causal, scale)
    if out is None:
        out = _sdpa_call(q, k, v, mask, causal, scale, None)
    return out.transpose(1, 2) if layout == "bshd" else out


def _folded(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, mask: torch.Tensor | None, **kw) -> torch.Tensor:
    """`attention()` on tensors with more than one batch dim: the leading dims are folded into B (K and V broadcast over
    them as Q does, the mask over `[..., H, Sq, Sk]`), and the output gets Q's leading dims back."""
    if q.dim() < 4 or k.dim() != q.dim() or v.dim() != q.dim():
        raise ValueError(f"attention takes [B, H, S, D] tensors (or more leading batch dims); got q {tuple(q.shape)}, "
                         f"k {tuple(k.shape)}, v {tuple(v.shape)}")
    lead = q.shape[:-3]
    k, v = (t.expand(*lead, *t.shape[-3:]).reshape(-1, *t.shape[-3:]) for t in (k, v))
    if mask is not None:
        if mask.dim() > q.dim():
            raise ValueError(f"an attention mask of {mask.dim()} dims for {q.dim()}-dim tensors")
        mask = mask.reshape((1,) * (q.dim() - mask.dim()) + tuple(mask.shape))
        mask = mask.expand(*lead, *mask.shape[-3:]).reshape(-1, *mask.shape[-3:])
    out = attention(q.reshape(-1, *q.shape[-3:]), k, v, mask=mask, **kw)
    return out.reshape(*lead, *out.shape[-3:])


def _sdpa_call(q, k, v, mask, causal, scale, variant: str | None) -> torch.Tensor:
    heads, got = q.shape[1], k.shape[1]
    gqa = heads != got
    if gqa and not _fused_takes_gqa(q, k, v, mask, causal):
        k, v, gqa = _repeat_kv(k, heads // got), _repeat_kv(v, heads // got), False
    return _sdpa(q, k, v, mask, causal, scale, gqa, variant)
