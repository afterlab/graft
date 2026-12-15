"""Quant compute policy on CPU (models-plan Q4s done-check): `python -m graft_core_dev.tiny.policy_check`.

1. Decisions under fake capabilities (sm_89, sm_100, sm_75, cpu): per format and override; streamed and LoRA never change them.
2. Native int8 (`torch._int_mm`) against the dequant path on CPU when this torch supports it, incl. a decoded w4a8 layer
   with its correction and a ConvRot layer; fp8 `_scaled_mm` only where the device runs it (skipped on CPU).
Prints one line per item and exits non-zero on a miss.
"""

from __future__ import annotations

import sys

import torch

from graft_core.components.quant import QuantLinear, build_weight, policy
from graft_core.components.quant.formats import WEIGHT_CLASSES
from graft_core.components.quant.spec import QuantSpec


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(("ok   " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    return ok


def decisions() -> bool:
    caps = {"sm_89": policy.Capabilities("cuda", 8, 9), "sm_100": policy.Capabilities("cuda", 10, 0),
            "sm_75": policy.Capabilities("cuda", 7, 5), "cpu": policy.Capabilities()}
    want = {  # fmt -> sm_89, sm_100, sm_75, cpu
        "fp8_scaled": ("dequant",) * 4,  # auto: native fp8 only when asked
        "fp8_scaled_hq": ("dequant",) * 4,
        "int8_rowwise": ("native", "native", "native", "dequant"),
        "int8_convrot": ("native", "native", "native", "dequant"),
        "w4a8": ("decode", "decode", "decode", "dequant"),
        "w6a8": ("decode", "decode", "decode", "dequant"),
        "nvfp4": ("dequant",) * 4,
        "mxfp8": ("dequant",) * 4,
        "convrot_w4a4": ("dequant",) * 4,
    }
    ok = True
    for fmt, row in want.items():
        got = tuple(policy.decide(QuantSpec(fmt), c) for c in caps.values())
        ok &= _check(f"decide {fmt}", got == row, f"{got}")
    spec = QuantSpec("int8_convrot", convrot=256)
    ok &= _check("override dequant", policy.decide(spec, caps["sm_89"], "dequant") == "dequant")
    fp8 = {name: policy.decide(QuantSpec("fp8_scaled"), c, "native") for name, c in caps.items()}
    ok &= _check("native fp8 when asked", fp8 == {"sm_89": "native", "sm_100": "native", "sm_75": "dequant", "cpu": "dequant"}, f"{fp8}")
    ok &= _check("full_precision_matrix_mult", policy.decide(QuantSpec("fp8_scaled", full_precision_mm=True), caps["sm_89"], "native") == "dequant")
    ok &= _check("fp32 compute fp8", policy.decide(QuantSpec("fp8_scaled"), caps["sm_89"], "native", compute_dtype=torch.float32) == "dequant")
    ok &= _check("streamed + LoRA side path stays native",
                 policy.decide(spec, caps["sm_89"], streamed=True, lora=True) == "native"
                 and policy.decide(spec, caps["cpu"], streamed=True, lora=True) == "dequant")
    return bool(ok)


def native_int8() -> bool:
    torch.manual_seed(0)
    ok = True
    for fmt, kwargs in (("int8_rowwise", {}), ("int8_convrot", {"convrot": 256}), ("w4a8", {"bits": 4, "convrot": 256})):
        w = torch.randn(96, 512) * 0.05
        cls = WEIGHT_CLASSES[fmt]
        tensors = cls.quantize(w, **kwargs)
        spec = QuantSpec(fmt, convrot=kwargs.get("convrot"), bits=kwargs.get("bits", 8), group_size=16 if fmt == "w4a8" else None,
                         codebook=fmt == "w4a8")
        weight = build_weight(spec, tensors)
        if fmt == "w4a8":
            weight = weight.decode_int8()
        x = torch.randn(2, 5, 512)
        layer = QuantLinear(512, 96, False, weight, torch.float32, device="cpu")
        want = layer.forward(x)  # CPU: dequant route
        layer._routes[torch.device("cpu")] = "native"
        try:
            got = layer.forward(x)
        except Exception as e:  # noqa: BLE001
            print(f"skip native int8 {fmt}: {type(e).__name__} on this CPU torch")
            continue
        rel = float((got - want).norm() / want.norm())
        ok &= _check(f"native int8 {fmt} vs dequant", rel < 0.03 and got.shape == want.shape, f"rel {rel:.4f}")
    return bool(ok)


def main() -> int:
    ok = decisions()
    ok &= native_int8()
    print("counts", policy.call_counts())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
