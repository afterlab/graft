"""Native / dequant / decode-at-load policy for quantised linears.

- `native`: the matmul runs on the low-precision tensor cores. int8 / ConvRot int8 (`torch._int_mm`, activations quantised
  per token in plain torch) qualify, and fp8 (e4m3 weights, `torch._scaled_mm`, sm_89 and up) when asked for (`native`):
  an accurate fp8 activation takes two e4m3 terms (see `native.fp8_linear`), and `_scaled_mm` accumulates in fp32,
  which a GeForce Ada card runs at its bf16 rate, so native fp8 is no faster than dequantising there; `auto` dequantises
  fp8.
  Weights in 4-bit codes (`int4`, `int4x2`, made from GGUF files for language models that write) run on torch's 4-bit kernel.
- `decode`: grouped w3a8..w6a8 weights are decoded once at load into int8 (int8 speed, 8-bit storage) and then run as
  int8 natively. A model whose int8 form would take more than `DECODED_SHARE` of the card's memory stays packed
  (`decodes_at_load`): a 4-bit file then keeps its size in RAM and on the card, and each layer is decoded to the same int8
  grid on the card when it is called. Without int8 matmul they stay packed and dequantise per call.
- `dequant`: everything else (nvfp4 / mxfp8 / w4a4: block-scaled MMA is Blackwell-only and no kernel is shipped; fp8
  e5m2; fp32 compute; the CPU; files that ask for `full_precision_matrix_mult`).

The decision depends on the device capability, the format and the user's choice only. Offloading, streaming and a LoRA
side path (forward hooks around the linear) never change it. User choice: the loader's `compute` argument, a model
descriptor's `compute` key, else the worker setting `GRAFT_QUANT_COMPUTE` (`auto` | `native` | `dequant`).

`call_counts()` gives the per-run counters of calls per (format, route); fallbacks (a native call the kernel refused) are
counted as `fallback` and logged once. Running out of memory is no refusal: the linear runs fewer tokens at once, and what
does not fit even so goes to the memory manager.
"""

from __future__ import annotations

import logging
import os
from collections import Counter
from dataclasses import dataclass
from typing import Any

import torch

from graft_core.components.quant.spec import QuantSpec

log = logging.getLogger("graft.quant")

ENV = "GRAFT_QUANT_COMPUTE"
MODES = ("auto", "native", "dequant")
NATIVE, DECODE, DEQUANT = "native", "decode", "dequant"
_WXA8 = ("w3a8", "w4a8", "w5a8", "w6a8")
DECODED_SHARE = 0.6  # of the card's memory: the rest is for activations, the text encoder or VAE, and other programs
_counts: Counter = Counter()
_warned: set = set()


@dataclass(frozen=True)
class Capabilities:
    kind: str = "cpu"  # "cuda" | "cpu"
    major: int = 0
    minor: int = 0

    @property
    def fp8_mm(self) -> bool:
        return self.kind == "cuda" and (self.major, self.minor) >= (8, 9)

    @property
    def int8_mm(self) -> bool:
        return self.kind == "cuda" and (self.major, self.minor) >= (7, 5)


_caps: dict[Any, Capabilities] = {}


def capabilities(device: Any) -> Capabilities:
    device = torch.device(device)
    if device.type != "cuda":
        return Capabilities()
    key = device.index if device.index is not None else torch.cuda.current_device()
    caps = _caps.get(key)
    if caps is None:
        caps = _caps[key] = Capabilities("cuda", *torch.cuda.get_device_capability(key))
    return caps


def configured_mode(override: str | None = None) -> str:
    mode = (override or os.environ.get(ENV, "auto")).strip().lower()
    if mode not in MODES:
        if ("mode", mode) not in _warned:
            _warned.add(("mode", mode))
            log.warning("quant compute %r is not one of %s: using auto", mode, ", ".join(MODES))
        return "auto"
    return mode


def decide(spec: QuantSpec, caps: Capabilities, mode: str = "auto", *, compute_dtype: torch.dtype = torch.bfloat16,
           streamed: bool = False, lora: bool = False) -> str:
    """`native`, `decode` or `dequant` for one layer. `streamed` and `lora` are accepted so callers can state them;
    they never change the answer."""
    if mode == "dequant" or spec.full_precision_mm:
        return DEQUANT
    if spec.fmt in ("fp8_scaled", "fp8_scaled_hq"):
        ok = mode == "native" and caps.fp8_mm and compute_dtype in (torch.bfloat16, torch.float16)
        return NATIVE if ok else DEQUANT
    if spec.fmt in ("int8_rowwise", "int8_convrot"):
        return NATIVE if caps.int8_mm else DEQUANT
    if spec.fmt in ("int4", "int4x2"):
        return NATIVE if caps.kind == "cuda" and compute_dtype == torch.bfloat16 else DEQUANT
    if spec.fmt in _WXA8:
        return DECODE if caps.int8_mm else DEQUANT
    return DEQUANT


def decodes_at_load(decoded_bytes: int, card_bytes: int) -> bool:
    """Whether w*a8 weights are decoded to int8 at load: yes while the decoded model leaves the card room to work."""
    return decoded_bytes <= DECODED_SHARE * card_bytes


def note(fmt: str, route: str) -> None:
    if not torch.compiler.is_compiling():
        _counts[(fmt, route)] += 1


def call_counts() -> dict[str, int]:
    """Calls per run so far, `"<format>/<route>": n`."""
    return {f"{f}/{r}": n for (f, r), n in sorted(_counts.items())}


def reset_counts() -> None:
    _counts.clear()


def fallback(fmt: str, error: Exception) -> None:
    note(fmt, "fallback")
    if ("fallback", fmt) not in _warned:
        _warned.add(("fallback", fmt))
        log.warning("native %s matmul failed (%s: %s): dequantising the calls it refuses", fmt, type(error).__name__,
                    str(error).splitlines()[0] if str(error) else "")
